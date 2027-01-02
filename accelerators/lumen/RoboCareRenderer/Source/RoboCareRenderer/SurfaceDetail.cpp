#include "RoboCareCapture.h"

#include "Engine/Texture2D.h"
#include "ImageCore.h"
#include "ImageUtils.h"
#include "ProceduralMeshComponent.h"

static UTexture2D* SurfaceTexture(const FImage& Image, TextureCompressionSettings Compression)
{
    auto* Map = Cast<UTexture2D>(FImageUtils::CreateTexture(ETextureClass::TwoD, Image,
        GetTransientPackage(), FString(), RF_Transient, false));
    if (!Map) return nullptr;
    Map->SRGB = Image.GammaSpace == EGammaSpace::sRGB;
    Map->CompressionSettings = Compression;
    Map->bFlipGreenChannel = Compression == TC_Normalmap;
    Map->NeverStream = true;
    Map->PostEditChange();
    return Map;
}

UTexture2D* URoboCareCapture::FabricNormal(const FString& Filename)
{
    FImage Image;
    if (!FImageUtils::LoadImage(*Filename, Image)) return nullptr;
    Image.GammaSpace = EGammaSpace::Linear;
    return SurfaceTexture(Image, TC_Normalmap);
}

// The resident's 2k atlas maps the vertical axis of the face to U. Only
// adjust the green channel of glTF's metallic-roughness map. Leave skin
// colour, closed eyelids and the character's original markings intact.
UTexture2D* URoboCareCapture::SkinRoughness()
{
    constexpr int32 Side = 512;
    FImage Image(Side, Side, ERawImageFormat::BGRA8, EGammaSpace::Linear);
    auto Pixels = Image.AsBGRA8();
    for (int32 Y = 0; Y < Side; ++Y)
    {
        for (int32 X = 0; X < Side; ++X)
        {
            const float U = (X + 0.5f) * 4.0f;
            const float V = (Y + 0.5f) * 4.0f - 1058.0f;
            auto Lobe = [U,V](float Center, float Height, float Width)
            {
                return FMath::Exp(-FMath::Square((U-Center)/Height) - FMath::Square(V/Width));
            };
            const float Rough = 0.6f - 0.09f * Lobe(1615, 45, 110)
                - 0.15f * Lobe(1730, 39, 22) - 0.17f * Lobe(1800, 14, 54);
            Pixels[Y*Side+X] = FColor(255, FMath::RoundToInt(255 * Rough), 0);
        }
    }
    return SurfaceTexture(Image, TC_Masks);
}

// The pothos atlas runs from the stem to the tip in U. Broad tonal
// variation and mip-filtered veins stay attached when the pot moves.
UTexture2D* URoboCareCapture::LeafColour()
{
    constexpr int32 Side = 256;
    FImage Image(Side, Side, ERawImageFormat::BGRA8, EGammaSpace::sRGB);
    auto Pixels = Image.AsBGRA8();
    for (int32 Y = 0; Y < Side; ++Y)
    {
        const float V = (Y + 0.5f) / Side - 0.5f;
        for (int32 X = 0; X < Side; ++X)
        {
            const float U = (X + 0.5f) / Side;
            const float Arc = FMath::Sin(UE_PI * U);
            const float D = FMath::Abs(V + 0.016f * Arc);
            const float Midrib = FMath::Exp(-FMath::Square(D / 0.012f));
            const float Phase = U * 6.0f - 3.1f * D + 0.12f * FMath::Sin(U * 10.0f);
            const float Veins = FMath::Exp(-FMath::Square(15 * (Phase - FMath::RoundToFloat(Phase))));
            const float Light = 0.73f + Arc * (0.13f - 0.25f * D + 0.18f * Midrib + 0.07f * Veins);
            Pixels[Y*Side+X] = FLinearColor(Light + Midrib * 0.1f, Light, Light * 0.87f).ToFColor(false);
        }
    }
    return SurfaceTexture(Image, TC_Default);
}

bool URoboCareCapture::UpdateFabric(UProceduralMeshComponent* Layer, const TArray<FVector>& Positions,
    const TArray<int32>& Indices, const TArray<FVector>& Normals, const TArray<FVector2D>& UV)
{
    const int32 Count = Positions.Num();
    if (!Layer || Count == 0 || Count != Normals.Num() || Count != UV.Num() || Indices.Num() % 3)
        return false;

    // The stream already splits UV seams and provides smooth, area-weighted normals.
    // Accumulate tangent directions per island without welding coincident vertices.
    TArray<FVector> U, V;
    U.SetNumZeroed(Count);
    V.SetNumZeroed(Count);
    for (int32 I = 0; I < Indices.Num(); I += 3)
    {
        const int32 A = Indices[I], B = Indices[I+1], C = Indices[I+2];
        if (!Positions.IsValidIndex(A) || !Positions.IsValidIndex(B) || !Positions.IsValidIndex(C))
            return false;
        const FVector2D S = UV[B] - UV[A], T = UV[C] - UV[A];
        const double Det = S.X * T.Y - S.Y * T.X;
        if (FMath::Abs(Det) < 1.e-12) continue;
        const FVector P = Positions[B] - Positions[A], Q = Positions[C] - Positions[A];
        const double Weight = (P ^ Q).Size() * FMath::Sign(Det);
        const FVector DU = (P * T.Y - Q * S.Y).GetSafeNormal() * Weight;
        const FVector DV = (Q * S.X - P * T.X).GetSafeNormal() * Weight;
        for (const int32 Vertex : {A, B, C})
        {
            U[Vertex] += DU;
            V[Vertex] += DV;
        }
    }
    TArray<FProcMeshTangent> Tangents;
    Tangents.Reserve(Count);
    for (int32 I = 0; I < Count; ++I)
    {
        const FVector N = Normals[I].GetSafeNormal(UE_SMALL_NUMBER, FVector::UpVector);
        FVector X = U[I] - N * (N | U[I]);
        if (!X.Normalize())
        {
            FVector Y;
            N.FindBestAxisVectors(X, Y);
        }
        Tangents.Emplace(X, ((N ^ X) | V[I]) < 0.0);
    }
    Layer->CreateMeshSection_LinearColor(0, Positions, Indices, Normals, UV, {}, Tangents, false);
    return true;
}
