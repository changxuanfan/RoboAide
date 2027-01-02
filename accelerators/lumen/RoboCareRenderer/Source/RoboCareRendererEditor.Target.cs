using UnrealBuildTool;

public class RoboCareRendererEditorTarget : TargetRules
{
    public RoboCareRendererEditorTarget(TargetInfo Target) : base(Target)
    {
        Type = TargetType.Editor;
        DefaultBuildSettings = BuildSettingsVersion.V8;
        IncludeOrderVersion = EngineIncludeOrderVersion.Unreal5_9;
        ExtraModuleNames.Add("RoboCareRenderer");
    }
}
