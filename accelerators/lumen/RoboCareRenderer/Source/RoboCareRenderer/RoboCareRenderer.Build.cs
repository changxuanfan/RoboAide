using UnrealBuildTool;

public class RoboCareRenderer : ModuleRules
{
    public RoboCareRenderer(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new[] {
            "Core", "CoreUObject", "Engine", "ImageCore", "ProceduralMeshComponent", "RHI", "RenderCore", "Renderer"
        });
    }
}
