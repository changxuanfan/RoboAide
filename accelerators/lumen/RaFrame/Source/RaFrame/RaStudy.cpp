#include "RaStudy.h"

#include "AssetCompilingManager.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/TextureRenderTarget2D.h"
#include "GameFramework/Actor.h"
#include "Misc/Crc.h"
#include "RHIGPUReadback.h"
#include "RenderCommandFence.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "Modules/ModuleManager.h"
#include "ProceduralMeshComponent.h"
#include "RenderingThread.h"

IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, RaFrame, "RaFrame");

void URaStudy::FinishAssets()
{
    FAssetCompilingManager::Get().FinishAllCompilation();
    FlushRenderingCommands();
}

bool URaStudy::SetTemporal(USceneCaptureComponent2D* Camera, bool Enabled)
{
    if (!Camera) return false;
    Camera->ShowFlags.SetAntiAliasing(true);
    Camera->ShowFlags.SetMotionBlur(false);
    Camera->ShowFlags.SetTemporalAA(Enabled);
    return Camera->ShowFlags.TemporalAA;
}

namespace
{
    constexpr int32 SlotBytes = 1920 * 1080 * 3;
    struct FReadSlot
    {
        TUniquePtr<FRHIGPUTextureReadback> Copy;
        FRenderCommandFence Fence;
        FIntPoint Size;
        bool Pending = false;
        FString Result;
    };
    FReadSlot Slots[2];
    uint8* Output = nullptr;

    bool OpenOutput()
    {
        if (Output) return true;
        const FString Path = FPlatformMisc::GetEnvironmentVariable(TEXT("RA_PIXELS"));
        int Fd = open(TCHAR_TO_UTF8(*Path), O_RDWR | O_NOFOLLOW);
        if (Fd < 0) return false;
        constexpr size_t Length = 2 * SlotBytes;
        struct stat Info;
        void* Address = MAP_FAILED;
        if (fstat(Fd, &Info) == 0 && Info.st_size == Length && S_ISREG(Info.st_mode))
            Address = mmap(nullptr, Length, PROT_WRITE | PROT_READ, MAP_SHARED, Fd, 0);
        close(Fd);
        if (Address == MAP_FAILED) return false;
        Output = static_cast<uint8*>(Address);
        return true;
    }

    FString Publish(const FColor* Pixels, int32 Pitch, int32 Index)
    {
        const auto Size = Slots[Index].Size;
        if (!Pixels || Pitch < Size.X) return TEXT("error");
        auto* Start = Output + SlotBytes * Index;
        auto* Dest = Start;
        for (int32 Y = 0; Y < Size.Y; ++Y)
        {
            const FColor* Row = Pixels + Pitch * Y;
            for (int32 X = 0; X < Size.X; ++X)
            {
                *Dest++ = Row[X].R;
                *Dest++ = Row[X].G;
                *Dest++ = Row[X].B;
            }
        }
        return FString::Printf(TEXT("%08x"), FCrc::MemCrc32(Start, Dest - Start));
    }
}

FString URaStudy::SubmitRgb(UTextureRenderTarget2D* Target, int32 Index, bool Asynchronous)
{
    if (!IsInGameThread() || !Target || Index < 0 || Index >= 2 ||
        Target->SizeX > 1920 || Target->SizeY > 1080 || !OpenOutput()) return TEXT("error");
    auto* Resource = Target->GameThread_GetRenderTargetResource();
    auto& Slot = Slots[Index];
    if (!Resource || Slot.Pending) return TEXT("error");
    Slot.Size = FIntPoint(Target->SizeX, Target->SizeY);
    if (!Asynchronous || Target->GetFormat() != PF_B8G8R8A8)
    {
        TArray<FColor> Pixels;
        if (!Resource->ReadPixels(Pixels) || Pixels.Num() != Slot.Size.X * Slot.Size.Y) return TEXT("error");
        return Publish(Pixels.GetData(), Slot.Size.X, Index);
    }
    if (!Slot.Copy) Slot.Copy = MakeUnique<FRHIGPUTextureReadback>(TEXT("RoboAideRGB"));
    Slot.Pending = true;
    ENQUEUE_RENDER_COMMAND(RaReadback)(
        [Resource, Copy = Slot.Copy.Get()](FRHICommandListImmediate& Commands)
        {
            Copy->EnqueueCopy(Commands, Resource->GetRenderTargetTexture());
        });
    // Wait for the render command to replace the previous GPU fence before polling.
    Slot.Fence.BeginFence();
    return TEXT("pending");
}

FString URaStudy::PollRgb(int32 Index)
{
    if (!IsInGameThread() || Index < 0 || Index >= 2 || !Slots[Index].Pending) return TEXT("error");
    auto& Slot = Slots[Index];
    if (!Slot.Fence.IsFenceComplete()) return TEXT("pending");
    if (Slot.Result.IsEmpty())
    {
        // Vulkan's staging texture must be mapped and released on the render thread.
        ENQUEUE_RENDER_COMMAND(RaMapReadback)(
            [Index](FRHICommandListImmediate& Commands)
            {
                auto& Read = Slots[Index];
                if (!Read.Copy->IsReady()) return;
                int32 Pitch = 0;
                const FColor* Pixels = static_cast<FColor*>(Read.Copy->Lock(Pitch));
                Read.Result = Publish(Pixels, Pitch, Index);
                if (Pixels) Read.Copy->Unlock();
            });
        Slot.Fence.BeginFence();
        return TEXT("pending");
    }
    Slot.Pending = false;
    FString Result = MoveTemp(Slot.Result);
    Slot.Result.Reset();
    return Result;
}

void URaStudy::ReleaseRgb()
{
    FlushRenderingCommands();
    for (auto& Slot : Slots) Slot.Copy.Reset();
    if (Output) munmap(Output, 2 * SlotBytes);
    Output = nullptr;
}

UProceduralMeshComponent* URaStudy::StreamLayer(UStaticMeshComponent* Source)
{
    if (!Source || !Source->GetOwner()) return nullptr;
    auto* Actor = Source->GetOwner();
    auto* Layer = NewObject<UProceduralMeshComponent>(Actor);
    Layer->SetMobility(EComponentMobility::Movable);
    Layer->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    Layer->SetAbsolute(true, true, true);
    Layer->SetWorldTransform(FTransform::Identity);
    Layer->SetMaterial(0, Source->GetMaterial(0));
    Actor->AddInstanceComponent(Layer);
    Layer->RegisterComponent();
    Source->SetVisibility(false);
    return Layer;
}
