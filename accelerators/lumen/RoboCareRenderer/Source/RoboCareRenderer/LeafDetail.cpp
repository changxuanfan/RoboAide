#include "RoboCareCapture.h"

#include "Components/StaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "KismetProceduralMeshLibrary.h"
#include "ProceduralMeshComponent.h"
#include "StaticMeshResources.h"

namespace
{
struct FBlade
{
    TArray<FVector> P, N;
    TArray<int32> Triangles;
    TArray<FVector2D> UV;
    TArray<FProcMeshTangent> Tangents;

    void SmoothRim()
    {
        // Preserve disconnected leaves and their UV islands. Only smooth
        // an open perimeter, keeping the stem and the tapered tip anchored.
        const int32 Original = P.Num();
        TMap<FIntPoint, int32> Midpoints;
        TSet<FIntPoint> Boundary;
        auto Split = [&](int32 A, int32 B)
        {
            const FIntPoint Key(FMath::Min(A, B), FMath::Max(A, B));
            if (const int32* Index = Midpoints.Find(Key))
            {
                Boundary.Remove(Key);
                return *Index;
            }
            Boundary.Add(Key);
            const FVector D = P[B] - P[A];
            const FVector Bend = N[B] * (D | N[B]) - N[A] * (D | N[A]);
            const int32 M = P.Add((P[A]+P[B])*0.5 + Bend*0.08);
            N.Add((N[A]+N[B]).GetSafeNormal());
            UV.Add((UV[A]+UV[B])*0.5);
            Tangents.Emplace((Tangents[A].TangentX+Tangents[B].TangentX).GetSafeNormal(),
                bool(Tangents[A].bFlipTangentY));
            Midpoints.Add(Key, M);
            return M;
        };
        TArray<int32> Refined;
        Refined.Reserve(Triangles.Num()*4);
        for (int32 I=0; I<Triangles.Num(); I+=3)
        {
            const int32 A=Triangles[I], B=Triangles[I+1], C=Triangles[I+2];
            const int32 AB=Split(A,B), BC=Split(B,C), CA=Split(C,A);
            Refined.Append({A,AB,CA, AB,B,BC, CA,BC,C, AB,BC,CA});
        }
        Triangles = MoveTemp(Refined);
        TArray<FVector> Delta;
        TArray<int32> Degree;
        Delta.SetNumZeroed(Original);
        Degree.SetNumZeroed(Original);
        for (const FIntPoint Edge : Boundary)
        {
            const FVector D = P[Edge.Y] - P[Edge.X];
            Delta[Edge.X] += D;
            Delta[Edge.Y] -= D;
            ++Degree[Edge.X];
            ++Degree[Edge.Y];
        }
        for (int32 I=0; I<Original; ++I)
            if (Degree[I] == 2 && UV[I].X > 0.05 && UV[I].X < 0.93)
                P[I] += (Delta[I] * 0.14).GetClampedToMaxSize(0.52);
    }
};
}

bool URoboCareCapture::RefineLeaves(UStaticMeshComponent* Source, const TArray<int32>& BladeSlots)
{
    if (!Source || !Source->GetOwner() || BladeSlots.IsEmpty()) return false;
    UStaticMesh* Mesh = Source->GetStaticMesh();
    if (!Mesh || !Mesh->GetRenderData() || Mesh->GetRenderData()->LODResources.IsEmpty()) return false;
    const auto& Sections = Mesh->GetRenderData()->LODResources[0].Sections;
    if (Sections.IsEmpty()) return false;
    TArray<FBlade> Parts;
    Parts.SetNum(Sections.Num());
    for (int32 I=0; I<Sections.Num(); ++I)
    {
        FBlade& Part = Parts[I];
        UKismetProceduralMeshLibrary::GetSectionFromStaticMesh(Mesh, 0, I, Part.P,
            Part.Triangles, Part.N, Part.UV, Part.Tangents);
        if (Part.P.IsEmpty() || Part.P.Num() != Part.N.Num() || Part.P.Num() != Part.UV.Num()
            || Part.P.Num() != Part.Tangents.Num()) return false;
        if (BladeSlots.Contains(Sections[I].MaterialIndex)) Part.SmoothRim();
    }
    // A child of the original component follows the pot and visibility
    // switches automatically. Never upload new triangles during motion.
    auto* Layer = NewObject<UProceduralMeshComponent>(Source->GetOwner());
    Layer->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    Layer->SetupAttachment(Source);
    Layer->SetMobility(Source->Mobility);
    Layer->SetCastShadow(Source->CastShadow);
    for (int32 I=0; I<Sections.Num(); ++I)
    {
        const FBlade& Part = Parts[I];
        Layer->SetMaterial(I, Source->GetMaterial(Sections[I].MaterialIndex));
        Layer->CreateMeshSection_LinearColor(I, Part.P, Part.Triangles, Part.N, Part.UV, {}, Part.Tangents, false);
    }
    Source->GetOwner()->AddInstanceComponent(Layer);
    Layer->RegisterComponent();
    Source->SetVisibility(false);
    return true;
}
