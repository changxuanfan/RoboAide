using UnrealBuildTool;

public class RaFrame : ModuleRules
{
    public RaFrame(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new[] {
            "Core", "CoreUObject", "Engine", "ProceduralMeshComponent", "RHI", "RenderCore", "Renderer"
        });
    }
}
