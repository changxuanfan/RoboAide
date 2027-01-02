#include "RoboCareCapture.h"

#include "AssetCompilingManager.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/TextureRenderTarget2D.h"
#include "Engine/StaticMeshActor.h"
#include "Engine/StaticMesh.h"
#include "Engine/World.h"
#include "Materials/MaterialInterface.h"
#include "MaterialShared.h"
#include "GameFramework/Actor.h"
#include "Misc/Crc.h"
#include "RHIGPUReadback.h"
#include "SceneViewExtension.h"
#include "SceneManagement.h"
#include "RenderUtils.h"
#include "ScreenPass.h"
#include "RenderGraphUtils.h"
#include "Misc/FileHelper.h"
#include "RenderCommandFence.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "Modules/ModuleManager.h"
#include "ProceduralMeshComponent.h"
#include "RenderingThread.h"

IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, RoboCareRenderer, "RoboCareRenderer");

void URoboCareCapture::FinishAssets()
{
    FAssetCompilingManager::Get().FinishAllCompilation();
    FlushRenderingCommands();
}

TArray<AStaticMeshActor*> URoboCareCapture::PlaceMeshes(UWorld* World, const TArray<UStaticMesh*>& Meshes)
{
    TArray<AStaticMeshActor*> Result;
    if (!World || !IsInGameThread()) return Result;
    Result.Reserve(Meshes.Num());
    FActorSpawnParameters Params;
    Params.ObjectFlags = RF_Transient;
    Params.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;
    for (UStaticMesh* Asset : Meshes)
    {
        if (!Asset) break;
        AStaticMeshActor* Actor = World->SpawnActor<AStaticMeshActor>(Params);
        if (!Actor) break;
        UStaticMeshComponent* Mesh = Actor->GetStaticMeshComponent();
        Mesh->SetMobility(EComponentMobility::Movable);
        Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);
        Mesh->SetGenerateOverlapEvents(false);
        // Select the conventional mesh before registration. A Nanite
        // proxy can only use opaque or masked surface materials.
        for (const FStaticMaterial& Slot : Asset->GetStaticMaterials())
        {
            if (Slot.MaterialInterface && IsTranslucentBlendMode(*Slot.MaterialInterface))
            {
                Mesh->bDisallowNanite = true;
                break;
            }
        }
        if (!Mesh->SetStaticMesh(Asset)) break;
        Result.Add(Actor);
    }
    // A short result means startup failed. The private editor is discarded.
    return Result;
}

#if RHI_RAYTRACING
namespace
{
    class FOfflineCapture final : public FSceneViewExtensionBase
    {
    public:
        explicit FOfflineCapture(const FAutoRegister& Auto) : FSceneViewExtensionBase(Auto) {}

        virtual void SetupView(FSceneViewFamily& Family, FSceneView& View) override
        {
            // A Motion pose is frozen between samples. Interactive invalidation
            // from editor ticks would discard accumulated lighting mid-pose.
            if (Family.RenderTarget == Target && Family.EngineShowFlags.PathTracing)
            {
                View.bIsOfflineRender = true;
            }
        }

        FRenderTarget* Target = nullptr;
    };
    TSharedPtr<FOfflineCapture, ESPMode::ThreadSafe> OfflineCapture;
}
#endif

bool URoboCareCapture::EnablePathTracing(USceneCaptureComponent2D* Camera, int32 Samples)
{
#if RHI_RAYTRACING
    if (!Camera || Samples < 2 || !IsRayTracingEnabled() || !GRHISupportsRayTracingShaders) return false;
    if (!IsInGameThread()) return false;
    if (!OfflineCapture)
    {
        OfflineCapture = FSceneViewExtensions::NewExtension<FOfflineCapture>();
    }
    OfflineCapture->Target = Camera->TextureTarget ? Camera->TextureTarget->GameThread_GetRenderTargetResource() : nullptr;
    Camera->bUseRayTracingIfEnabled = true;
    Camera->ShowFlags.SetPathTracing(true);
    Camera->ShowFlags.SetMotionBlur(false);
    Camera->ShowFlags.SetTemporalAA(false);
    FPostProcessSettings& Settings = Camera->PostProcessSettings;
    Settings.bOverride_PathTracingSamplesPerPixel = true;
    Settings.PathTracingSamplesPerPixel = Samples;
    Settings.bOverride_PathTracingMaxBounces = true;
    Settings.PathTracingMaxBounces = 8;
    Settings.bOverride_PathTracingEnableDenoiser = true;
    Settings.PathTracingEnableDenoiser = true;
    return Camera->ShowFlags.PathTracing;
#else
    return false;
#endif
}

int32 URoboCareCapture::PathSamples(USceneCaptureComponent2D* Camera)
{
#if RHI_RAYTRACING
    if (Camera && IsInGameThread() && Camera->ShowFlags.PathTracing)
    {
        FlushRenderingCommands();
        if (FSceneViewStateInterface* State = Camera->GetViewState(0))
        {
            return static_cast<int32>(State->GetPathTracingSampleIndex());
        }
    }
#endif
    return -1;
}

bool URoboCareCapture::SetTemporal(USceneCaptureComponent2D* Camera, bool Enabled)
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
    FReadSlot Slots[4];
    int32 Capacity = 0;
    uint8* Output = nullptr;

    bool OpenOutput()
    {
        if (Output) return true;
        const FString Path = FPlatformMisc::GetEnvironmentVariable(TEXT("ROBOCARE_PIXELS"));
        int Fd = open(TCHAR_TO_UTF8(*Path), O_RDWR | O_NOFOLLOW);
        if (Fd < 0) return false;

        struct stat Info;
        void* Address = MAP_FAILED;
        if (fstat(Fd, &Info) == 0 && S_ISREG(Info.st_mode) &&
            Info.st_size >= 2 * SlotBytes && Info.st_size <= 4 * SlotBytes && Info.st_size % SlotBytes == 0)
        {
            Capacity = Info.st_size / SlotBytes;
            Address = mmap(nullptr, Info.st_size, PROT_WRITE | PROT_READ, MAP_SHARED, Fd, 0);
        }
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

FString URoboCareCapture::SubmitRgb(UTextureRenderTarget2D* Target, int32 Index, bool Asynchronous)
{
    if (!IsInGameThread() || !Target || Index < 0 || Index >= 4 ||
        Target->SizeX > 1920 || Target->SizeY > 1080 || !OpenOutput() || Index >= Capacity) return TEXT("error");
    auto* Resource = Target->GameThread_GetRenderTargetResource();
    auto& Slot = Slots[Index];
    if (!Resource || Slot.Pending) return TEXT("error");
    const FIntPoint Size(Target->SizeX, Target->SizeY);
    // UE retains the first staging extent for a readback object. Slots
    // rotate across head and wrist views, including supersampled frames.
    if (Slot.Copy && Slot.Size != Size) Slot.Copy.Reset();
    Slot.Size = Size;
    if (!Asynchronous || Target->GetFormat() != PF_B8G8R8A8)
    {
        TArray<FColor> Pixels;
        if (!Resource->ReadPixels(Pixels) || Pixels.Num() != Slot.Size.X * Slot.Size.Y) return TEXT("error");
        return Publish(Pixels.GetData(), Slot.Size.X, Index);
    }
    if (!Slot.Copy) Slot.Copy = MakeUnique<FRHIGPUTextureReadback>(TEXT("RoboCareRGB"));
    Slot.Pending = true;
    ENQUEUE_RENDER_COMMAND(RoboCareReadback)(
        [Resource, Copy = Slot.Copy.Get()](FRHICommandListImmediate& Commands)
        {
            Copy->EnqueueCopy(Commands, Resource->GetRenderTargetTexture());
        });
    // Wait for the render command to replace the previous GPU fence before polling.
    Slot.Fence.BeginFence();
    return TEXT("pending");
}

FString URoboCareCapture::PollRgb(int32 Index)
{
    if (!IsInGameThread() || Index < 0 || Index >= Capacity || !Slots[Index].Pending) return TEXT("error");
    auto& Slot = Slots[Index];
    if (!Slot.Fence.IsFenceComplete()) return TEXT("pending");
    if (Slot.Result.IsEmpty())
    {
        // Vulkan's staging texture must be mapped and released on the render thread.
        ENQUEUE_RENDER_COMMAND(RoboCareMapReadback)(
            [Index](FRHICommandListImmediate& Commands)
            {
                auto& Read = Slots[Index];
                if (!Read.Copy->IsReady()) return;
                int32 Pitch = 0, Height = 0;
                const FColor* Pixels = static_cast<FColor*>(Read.Copy->Lock(Pitch, &Height));
                Read.Result = Height >= Read.Size.Y ? Publish(Pixels, Pitch, Index) : FString(TEXT("error"));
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

// Optional measurement of the opaque depth actually used for a colour frame.
// No second scene capture. Disabled on the observation path.
namespace
{
    class FDepthProbe : public FSceneViewExtensionBase
    {
    public:
        explicit FDepthProbe(const FAutoRegister& Auto, FRenderTarget* InTarget)
            : FSceneViewExtensionBase(Auto), Target(InTarget), Copy(TEXT("RoboCareDepth")) {}

        virtual void PostRenderBasePassDeferred_RenderThread(
            FRDGBuilder& Graph, FSceneView& View, const FRenderTargetBindingSlots& Bindings,
            TRDGUniformBufferRef<FSceneTextureUniformParameters>) override
        {
            if (Captured || View.Family->RenderTarget != Target) return;
            FRDGTextureRef Depth = Bindings.DepthStencil.GetTexture();
            if (!Depth) return;
            Size = View.UnscaledViewRect.Size();
            if (Size.X > Depth->Desc.Extent.X || Size.Y > Depth->Desc.Extent.Y) return;
            auto Desc = FRDGTextureDesc::Create2D(Size, PF_R32_FLOAT, FClearValueBinding::None,
                TexCreate_RenderTargetable | TexCreate_ShaderResource);
            auto Linear = Graph.CreateTexture(Desc, TEXT("RoboCareDeviceZ"));
            AddDrawTexturePass(Graph, FScreenPassViewInfo(View), Depth, Linear,
                               View.UnscaledViewRect.Min, FIntPoint::ZeroValue, Size);
            AddEnqueueCopyPass(Graph, &Copy, Linear);
            const auto& Projection = View.ViewMatrices.GetViewToClip();
            Scale = Projection.M[3][2] / 100.0;
            Bias = Projection.M[2][2];
            Captured = true;
        }

        FRenderTarget* Target;
        FRHIGPUTextureReadback Copy;
        FIntPoint Size;
        bool Captured = false;
        double Scale = 0, Bias = 0;
    };
    TSharedPtr<FDepthProbe, ESPMode::ThreadSafe> Probe;
}

void URoboCareCapture::ArmDepth(USceneCaptureComponent2D* Camera)
{
    if (!Camera || !Camera->TextureTarget || Probe) return;
    Probe = FSceneViewExtensions::NewExtension<FDepthProbe>(Camera->TextureTarget->GameThread_GetRenderTargetResource());
    Camera->SceneViewExtensions.Add(Probe);
}

bool URoboCareCapture::SaveDepth()
{
    if (!Probe) return false;
    TArray<float> Metres;
    ENQUEUE_RENDER_COMMAND(RoboCareReadDepth)(
        [&Metres](FRHICommandListImmediate& Commands)
        {
            if (!Probe->Captured || !Probe->Copy.IsReady()) return;
            int32 Pitch = 0;
            const float* Src = static_cast<const float*>(Probe->Copy.Lock(Pitch));
            if (!Src) return;
            const auto Size = Probe->Size;
            if (Pitch >= Size.X)
            {
                Metres.Reserve(Size.X * Size.Y);
                for (int32 Y = 0; Y < Size.Y; ++Y)
                    for (int32 X = 0; X < Size.X; ++X)
                    {
                        double Z = Src[Y * Pitch + X] - Probe->Bias;
                        Metres.Add(Z > 0 ? float(Probe->Scale / Z) : 0.f);
                    }
            }
            Probe->Copy.Unlock();
        });
    FlushRenderingCommands();
    Probe.Reset();
    const FString Dir = FPlatformMisc::GetEnvironmentVariable(TEXT("ROBOCARE_FRAME_DIR"));
    return !Metres.IsEmpty() && FFileHelper::SaveArrayToFile(
        TArrayView<const uint8>(reinterpret_cast<const uint8*>(Metres.GetData()), Metres.Num()*sizeof(float)),
        *(Dir / TEXT("depth.bin")));
}


void URoboCareCapture::ReleaseRgb()
{
    FlushRenderingCommands();
    Probe.Reset();
    for (auto& Slot : Slots) Slot.Copy.Reset();
    if (Output) munmap(Output, Capacity * SlotBytes);
    Output = nullptr;
}

UProceduralMeshComponent* URoboCareCapture::StreamLayer(UStaticMeshComponent* Source)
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
