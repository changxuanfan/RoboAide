#include "RaStudy.h"

#include "AssetCompilingManager.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/TextureRenderTarget2D.h"
#include "GameFramework/Actor.h"
#include "Misc/Crc.h"
#include "Misc/FileHelper.h"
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

FString URaStudy::ReadRgb(UTextureRenderTarget2D* Target, int32 Index)
{
    // Exactly one outstanding frame. The producer cannot overwrite an unread image.
    const FString Dir = FPlatformMisc::GetEnvironmentVariable(TEXT("RA_TEST"));
    if (!IsInGameThread() || !Target || Index != 0 || Dir.IsEmpty() ||
        Target->SizeX > 1920 || Target->SizeY > 1080) return {};

    TArray<FColor> Colors;
    auto* Resource = Target->GameThread_GetRenderTargetResource();
    if (!Resource || !Resource->ReadPixels(Colors) || Colors.Num() != Target->SizeX * Target->SizeY) return {};

    TArray<uint8> Bytes;
    Bytes.Reserve(3 * Colors.Num());
    for (const FColor& Color : Colors)
    {
        Bytes.Add(Color.R);
        Bytes.Add(Color.G);
        Bytes.Add(Color.B);
    }

    if (!FFileHelper::SaveArrayToFile(Bytes, *(Dir / TEXT("frame0000.rgb")),
                                     &IFileManager::Get(), FILEWRITE_NoReplaceExisting)) return {};
    return FString::Printf(TEXT("%08x"), FCrc::MemCrc32(Bytes.GetData(), Bytes.Num()));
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
