#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "RaStudy.generated.h"

// Called by the offscreen editor on its game thread. MuJoCo owns the dynamics.
UCLASS()
class RAFRAME_API URaStudy : public UBlueprintFunctionLibrary
{
    GENERATED_BODY()
public:
    UFUNCTION(BlueprintCallable, Category="RoboAide")
    static void FinishAssets();

    // Offline only. A failed capability or sample check must abort the frame.
    UFUNCTION(BlueprintCallable, Category="RoboAide")
    static bool EnablePathTracing(class USceneCaptureComponent2D* Camera, int32 Samples);

    UFUNCTION(BlueprintCallable, Category="RoboAide")
    static int32 PathSamples(class USceneCaptureComponent2D* Camera);

    // Spawn transient placements without editor selection or undo transactions.
    UFUNCTION(BlueprintCallable, Category="RoboAide")
    static TArray<class AStaticMeshActor*> PlaceMeshes(class UWorld* World, const TArray<class UStaticMesh*>& Meshes);

    UFUNCTION(BlueprintCallable, Category="RoboAide")
    static bool SetTemporal(class USceneCaptureComponent2D* Camera, bool Enabled);

    UFUNCTION(BlueprintCallable, Category="RoboAide")
    static FString SubmitRgb(class UTextureRenderTarget2D* Target, int32 Index, bool Asynchronous);

    UFUNCTION(BlueprintCallable, Category="RoboAide")
    static FString PollRgb(int32 Index);

    UFUNCTION(BlueprintCallable, Category="RoboAide")
    static void ReleaseRgb();

    UFUNCTION(BlueprintCallable, Category="RoboAide")
    static void ArmDepth(class USceneCaptureComponent2D* Camera);

    UFUNCTION(BlueprintCallable, Category="RoboAide")
    static bool SaveDepth();

    UFUNCTION(BlueprintCallable, Category="RoboAide")
    static class UProceduralMeshComponent* StreamLayer(class UStaticMeshComponent* Source);
};
