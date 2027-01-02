#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "RoboCareCapture.generated.h"

// Called by the offscreen editor on its game thread. MuJoCo owns the dynamics.
UCLASS()
class ROBOCARERENDERER_API URoboCareCapture : public UBlueprintFunctionLibrary
{
    GENERATED_BODY()
public:
    UFUNCTION(BlueprintCallable, Category="RoboCare")
    static void FinishAssets();

    // Offline only. A failed capability or sample check must abort the frame.
    UFUNCTION(BlueprintCallable, Category="RoboCare")
    static bool EnablePathTracing(class USceneCaptureComponent2D* Camera, int32 Samples);

    UFUNCTION(BlueprintCallable, Category="RoboCare")
    static int32 PathSamples(class USceneCaptureComponent2D* Camera);

    // Spawn transient placements without editor selection or undo transactions.
    UFUNCTION(BlueprintCallable, Category="RoboCare")
    static TArray<class AStaticMeshActor*> PlaceMeshes(class UWorld* World, const TArray<class UStaticMesh*>& Meshes);

    UFUNCTION(BlueprintCallable, Category="RoboCare")
    static bool SetTemporal(class USceneCaptureComponent2D* Camera, bool Enabled);

    UFUNCTION(BlueprintCallable, Category="RoboCare")
    static FString SubmitRgb(class UTextureRenderTarget2D* Target, int32 Index, bool Asynchronous);

    UFUNCTION(BlueprintCallable, Category="RoboCare")
    static FString PollRgb(int32 Index);

    UFUNCTION(BlueprintCallable, Category="RoboCare")
    static void ReleaseRgb();

    UFUNCTION(BlueprintCallable, Category="RoboCare")
    static void ArmDepth(class USceneCaptureComponent2D* Camera);

    UFUNCTION(BlueprintCallable, Category="RoboCare")
    static bool SaveDepth();

    UFUNCTION(BlueprintCallable, Category="RoboCare")
    static class UProceduralMeshComponent* StreamLayer(class UStaticMeshComponent* Source);

    // Bind detail to a transient material without modifying the shared native library.
    UFUNCTION(BlueprintCallable, Category="RoboCare")
    static class UTexture2D* FabricNormal(const FString& Filename);

    UFUNCTION(BlueprintCallable, Category="RoboCare")
    static class UTexture2D* LeafColour();

    UFUNCTION(BlueprintCallable, Category="RoboCare")
    static bool RefineLeaves(class UStaticMeshComponent* Source, const TArray<int32>& BladeSlots);

    UFUNCTION(BlueprintCallable, Category="RoboCare")
    static class UTexture2D* SkinRoughness();

    UFUNCTION(BlueprintCallable, Category="RoboCare")
    static bool UpdateFabric(class UProceduralMeshComponent* Layer, const TArray<FVector>& Positions,
        const TArray<int32>& Indices, const TArray<FVector>& Normals, const TArray<FVector2D>& UV);
};
