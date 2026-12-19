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

    UFUNCTION(BlueprintCallable, Category="RoboAide")
    static bool SetTemporal(class USceneCaptureComponent2D* Camera, bool Enabled);

    UFUNCTION(BlueprintCallable, Category="RoboAide")
    static FString ReadRgb(class UTextureRenderTarget2D* Target, int32 Index);

    UFUNCTION(BlueprintCallable, Category="RoboAide")
    static class UProceduralMeshComponent* StreamLayer(class UStaticMeshComponent* Source);
};
