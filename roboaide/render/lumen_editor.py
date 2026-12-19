"""RaFrame offscreen worker. Runs in UE's Python interpreter, never the robot process."""

import json
import os
import select
import socket
import time
import traceback
from collections import deque
from pathlib import Path

import unreal as ue

root = Path(os.environ["RA_TEST"])
channel = socket.socket(socket.AF_UNIX)
channel.connect("\0" + os.environ["RA_SOCKET"])
incoming = bytearray()
pending = deque()
callback = None


def publish(name, data):
    tmp = root / (name + ".part")
    tmp.write_text(json.dumps(data))
    tmp.replace(root / name)


def transform(actor, p):
    actor.set_actor_location_and_rotation(ue.Vector(*p[:3]), ue.Rotator(pitch=p[3], yaw=p[4], roll=p[5]), False, True)
    if len(p) == 9:
        actor.set_actor_scale3d(ue.Vector(*p[6:]))


def spawn(cls):
    return editor.spawn_actor_from_class(cls, ue.Vector(), ue.Rotator(), True)


class Renderer:
    def __init__(self):
        self.assets = {}
        self.preloaded = {}
        self.pool = {}
        self.chunks = []
        self.views = {}
        self.view = None
        self.new_camera()
        self.actors = {}
        self.lights = {}
        self.last = {}
        self.surfaces = {}
        self.layers = {}
        self.previous_surface = {}
        self.textures = {}
        self.previous_lights = None
        self.ready = False
        self.warm = 0
        for var, value in [
            ("r.Shadow.Virtual.OnePassProjection.MaxLightsPerPixel", 32),
            ("r.AntiAliasingMethod", 2),
            ("r.Lumen.ScreenProbeGather.DownsampleFactor", 8),
            ("r.Lumen.ScreenProbeGather.TracingOctahedronResolution", 8),
            ("r.Lumen.Reflections.DownsampleFactor", 2),
            ("r.TemporalAACurrentFrameWeight", 0.45),
            ("mi.MemoryResetDelay", 250),
            ("t.MaxFPS", 0),
        ]:
            ue.SystemLibrary.execute_console_command(world, f"{var} {value}")

    def new_camera(self):
        self.camera = spawn(ue.SceneCapture2D)
        self.capture = self.camera.get_component_by_class(ue.SceneCaptureComponent2D)
        for key, value in dict(
            capture_every_frame=False,
            capture_on_movement=False,
            always_persist_rendering_state=True,
            capture_source=ue.SceneCaptureSource.SCS_FINAL_COLOR_LDR,
            post_process_blend_weight=1.0,
        ).items():
            self.capture.set_editor_property(key, value)
        if not ue.RaStudy.set_temporal(self.capture, True):
            raise RuntimeError("TAA unavailable")
        self.resolution = None
        self.exposure = None
        self.rt = None

    def select_camera(self, name):
        if name == self.view:
            return
        if self.view is not None:
            self.views[self.view] = self.camera, self.capture, self.resolution, self.exposure, self.rt
            if name in self.views:
                self.camera, self.capture, self.resolution, self.exposure, self.rt = self.views.pop(name)
            elif len(self.views) < 3:
                self.new_camera()
            else:
                # Reuse the oldest target with a camera cut. Never grow beyond three.
                self.camera, self.capture, self.resolution, self.exposure, self.rt = self.views.pop(next(iter(self.views)))
        self.view = name

    def import_chunk(self, filename):
        # Import meshes as assets only. Creating level actors during import
        # makes each subsequent material build visit the growing scene.
        params = ue.ImportAssetParameters()
        params.set_editor_property("is_automated", True)
        manager = ue.InterchangeManager.get_interchange_manager_scripted()
        pipeline = ue.load_asset("/Interchange/Pipelines/DefaultGLTFAssetsPipeline")
        settings = pipeline.get_editor_property("MeshPipeline")
        collision = settings.get_editor_property("bCollision")
        try:
            settings.set_editor_property("bCollision", False)
            source = manager.create_source_data(str(root / filename))
            items = manager.import_asset("/Game/Online", source, params)
        finally:
            settings.set_editor_property("bCollision", collision)
        if not items:
            raise RuntimeError("Could not import glTF " + filename)
        for asset in items:
            if isinstance(asset, ue.StaticMesh):
                label = asset.get_name()
                if label in self.assets:
                    raise RuntimeError(f"Duplicate Lumen mesh {label}")
                self.assets[label] = asset
        self.chunks.append(filename)
        del items, source
        ue.RaStudy.finish_assets()
        ue.collect_garbage()

    def setup(self, packet):
        registry = root / "meshes.json"
        alias_file = root / "aliases.json"
        aliases = json.loads(alias_file.read_bytes()) if alias_file.exists() else {}
        if registry.is_file():
            for label, path in json.loads(registry.read_bytes()).items():
                asset = self.preloaded.get(path) or ue.load_asset(path)
                if not asset:
                    raise RuntimeError(f"Missing prepared Unreal mesh {path}")
                self.assets[label] = asset
        else:
            chunks = packet["chunks"]
            if self.chunks != chunks[:len(self.chunks)]:
                raise RuntimeError("Lumen export changed during import")
            for filename in chunks[len(self.chunks):]:
                self.import_chunk(filename)
            if packet.get("save_assets") and ue.EditorAssetLibrary.save_directory("/Game/Online", False, True):
                publish("meshes.json", {name: asset.get_path_name() for name, asset in self.assets.items()})
        self.preloaded.clear()
        placements = self.assets
        for label, parent in packet.get("instances", {}).items():
            placements[label] = placements[parent]
            if parent in aliases:
                aliases[label] = aliases[parent]
        if placements.keys() != packet["objects"].keys():
            missing = packet["objects"].keys() - placements.keys()
            extra = placements.keys() - packet["objects"].keys()
            raise RuntimeError(f"Imported scene mismatch: missing {len(missing)} {sorted(missing)[:5]}, extra {sorted(extra)[:5]}")
        actors = []
        missing = []
        for mesh in placements.values():
            actor = self.pool.pop(mesh.get_path_name(), None)
            actors.append(actor)
            if actor is None:
                missing.append(mesh)
        for actor in self.pool.values():
            actor.destroy_actor()
        self.pool.clear()
        if missing:
            created = ue.RaStudy.place_meshes(world, missing)
            if len(created) != len(missing):
                raise RuntimeError("Failed to place remaining Lumen meshes")
            new = iter(created)
            actors = [actor if actor is not None else next(new) for actor in actors]
        # Lumen's low-resolution reflection rays leave dark speckles on
        # the smooth metal finger links. Share one satin finish per source.
        meta = json.loads((root / "lumen-meta.json").read_bytes())
        names = meta["materials"]
        self.backdrop = next((key for key, name in meta["actors"] if name == "backdrop"), None)
        self.lawn = any(name.startswith("shell_ground_") for _, name in meta["actors"])
        brushed = {}
        for label, actor in zip(placements, actors):
            mesh = actor.get_component_by_class(ue.StaticMeshComponent)
            if label in packet["translucent"]:
                mesh.set_editor_property("disallow_nanite", True)
            if label == self.backdrop and packet.get("sky_only"):
                mesh.set_cast_shadow(False)
            self.actors[label] = actor
            for i in range(mesh.get_num_materials()):
                mat = mesh.get_material(i)
                if not mat:
                    continue
                name = aliases.get(label, {}).get(mat.get_name(), mat.get_name())
                if names.get(name) == "robot/metal":
                    if mat not in brushed:
                        brushed[mat] = mesh.create_dynamic_material_instance(i)
                        brushed[mat].set_scalar_parameter_value("RoughnessFactor", 0.43)
                        brushed[mat].set_scalar_parameter_value("MetallicFactor", 0.85)
                    else:
                        mesh.set_material(i, brushed[mat])
                elif names.get(name) == "win_glass":
                    # A double pane contributes four blended surfaces.
                    glass = mesh.create_dynamic_material_instance(i)
                    glass.set_vector_parameter_value("BaseColorFactor", ue.LinearColor(0.81, 0.9, 0.96, 0.022))
                elif name == "Water":
                    # The two visible sides of a stream stack their opacity.
                    water = mesh.create_dynamic_material_instance(i)
                    water.set_vector_parameter_value("BaseColorFactor", ue.LinearColor(0.15, 0.33, 0.45, 0.23))
                elif name in packet["materials"]:
                    self.surfaces.setdefault(name, []).append(mesh.create_dynamic_material_instance(i))
        self.assets.clear()
        ue.RaStudy.finish_assets()
        report = {}
        for name, instances in self.surfaces.items():
            mat = instances[0].get_editor_property("parent")
            report[name] = dict(
                textures=[str(k) for k in ue.MaterialEditingLibrary.get_texture_parameter_names(mat)],
                vectors=[str(k) for k in ue.MaterialEditingLibrary.get_vector_parameter_names(mat)],
            )
        publish("parameters.json", report)
        self.ready = True
        self.warm = 60
        publish("imported.json", dict(actors=len(self.actors), sample=next(iter(self.actors))))

    def deform(self, changes):
        if not changes:
            return

        def vector_array(kind, count):
            data = ue.Array.cast(kind, [kind()] * count)
            view = memoryview(data).cast("B")
            if stream.readinto(view) != len(view):
                raise RuntimeError("Incomplete vertex buffer")
            return data

        with (root / f"deform{self.slot}.bin").open("rb") as stream:
            for label, (count, size) in changes.items():
                if not count and label not in self.layers:
                    continue
                if label not in self.layers:
                    actor = self.actors[label]
                    actor.set_actor_hidden_in_game(False)
                    source = actor.get_component_by_class(ue.StaticMeshComponent)
                    self.layers[label] = ue.RaStudy.stream_layer(source)
                layer = self.layers[label]
                if not count:
                    layer.clear_all_mesh_sections()
                    continue
                xyz = vector_array(ue.Vector, count)
                normals = vector_array(ue.Vector, count)
                uv = vector_array(ue.Vector2D, count)
                idx = vector_array(int, size)
                layer.create_mesh_section_linear_color(0, xyz, idx, normals, uv, [], [], [], [], [], False)
            if stream.read(1):
                raise RuntimeError("Unexpected vertex data")

    def displays(self, materials):
        for name, values in materials.items():
            if values == self.previous_surface.get(name):
                continue
            base, glow, picture = values
            if picture and picture not in self.textures:
                tex = ue.RenderingLibrary.import_file_as_texture2d(world, str(root / (picture + ".png")))
                if not tex:
                    raise RuntimeError(f"Cannot upload {name}")
                if len(self.textures) >= 64:
                    self.textures.pop(next(iter(self.textures)))
                self.textures[picture] = tex
            for instance in self.surfaces.get(name, []):
                if picture:
                    for key in ["BaseColorTexture", "EmissiveTexture"]:
                        instance.set_texture_parameter_value(key, self.textures[picture])
                instance.set_vector_parameter_value("BaseColorFactor", ue.LinearColor(*base, 1.0))
                instance.set_vector_parameter_value("EmissiveFactor", ue.LinearColor(*glow, 1.0))
        self.previous_surface = materials

    def illuminate(self, lights):
        if self.previous_lights == lights:
            return
        self.previous_lights = lights
        for name, kind, position, rgb, power, size in lights:
            if name not in self.lights:
                cls = dict(SUN=ue.DirectionalLight, AREA=ue.RectLight).get(kind, ue.PointLight)
                actor = spawn(cls)
                light = actor.get_component_by_class(ue.LightComponent)
                light.set_mobility(ue.ComponentMobility.MOVABLE)
                if kind != "SUN":
                    light.set_intensity_units(ue.LightUnits.LUMENS)
                    light.set_attenuation_radius(335.0)
                if kind == "AREA":
                    light.set_source_width(max(2.0, size * 88.6))
                    light.set_source_height(max(2.0, size * 88.6))
                self.lights[name] = actor, light
            actor, light = self.lights[name]
            transform(actor, position[:6])
            light.set_light_color(ue.LinearColor(*rgb, 1.0), False)
            light.set_intensity(power * (80 if kind == "SUN" else 10))

    def update(self, packet):
        if not self.ready:
            if packet.get("offline") and not path_samples:
                # Denser light probes and stronger temporal smoothing for review.
                ue.SystemLibrary.execute_console_command(world, "r.Lumen.ScreenProbeGather.DownsampleFactor 4")
                ue.SystemLibrary.execute_console_command(world, "r.TemporalAACurrentFrameWeight 0.2")
            self.setup(packet)
        for name, p in packet["objects"].items():
            if name in self.last and p == self.last[name]:
                continue
            actor = self.actors[name]
            actor.set_actor_hidden_in_game(p is None)
            if p is not None:
                if name == self.backdrop and self.lawn:
                    # The projected ground and physical lawn are coplanar.
                    # Move only the visual backdrop below the lawn (UE cm).
                    p = list(p)
                    p[2] -= 5.0
                transform(actor, p)
        self.last.update(packet["objects"])
        if "lights" in packet:
            self.illuminate(packet["lights"])
        if "materials" in packet:
            self.displays(packet["materials"])
        self.deform(packet.get("layers", {}))
        mounted = packet.get("view")
        if mounted:
            self.select_camera(mounted)
        cap = self.capture
        if packet.get("cut"):
            cap.set_editor_property("camera_cut_this_frame", True)
            self.warm = max(self.warm, 6 if mounted else 24)
        transform(self.camera, packet["camera"])
        cap.set_editor_property("fov_angle", packet["hfov"])
        if packet.get("settle"):
            self.warm = max(self.warm, 10 if mounted and self.views else 64)
        if self.resolution != packet["size"]:
            self.resolution = packet["size"]
            self.rt = ue.RenderingLibrary.create_render_target2d(
                world, *self.resolution, ue.TextureRenderTargetFormat.RTF_RGBA8
            )
            cap.set_editor_property("texture_target", self.rt)
            self.warm = max(self.warm, 3)
        ev = packet.get("ev", 6.72)
        if ev != self.exposure:
            pp = cap.get_editor_property("post_process_settings")
            for key in ["dynamic_global_illumination_method", "reflection_method"]:
                pp.set_editor_property("override_" + key, True)
                pp.set_editor_property(key, type(pp.get_editor_property(key)).LUMEN)
            values = dict(
                auto_exposure_min_brightness=ev,
                auto_exposure_max_brightness=ev,
                auto_exposure_bias=0.0,
                motion_blur_amount=0.0,
                bloom_intensity=0.05,
                vignette_intensity=0.0,
                lens_flare_intensity=0.0,
                film_toe=0.35,
                film_slope=0.82,
                color_saturation=ue.Vector4(1.0, 1.0, 1.0, 0.78),
            )
            for key, v in values.items():
                pp.set_editor_property("override_" + key, True)
                pp.set_editor_property(key, v)
            cap.set_editor_property("post_process_settings", pp)
            self.exposure = ev


def finish():
    ue.unregister_slate_post_tick_callback(callback)
    ue.RaStudy.release_rgb()
    channel.close()
    ue.EditorPythonScripting.set_keep_python_script_alive(False)


def reply(data):
    channel.sendall(json.dumps(data).encode() + b"\n")


def tick(delta):
    try:
        if (root / "stop").exists() or os.getppid() == 1:
            finish()
            return
        if path_samples and not renderer.ready:
            if not hasattr(ue.RaStudy, "enable_path_tracing"):
                raise RuntimeError("Rebuild RaFrame to enable offline path tracing")
            if not ue.RaStudy.enable_path_tracing(renderer.capture, path_samples):
                raise RuntimeError("Unreal path tracing unavailable. Check the Vulkan ray tracing profile, driver and Unreal build. No Lumen fallback.")
        if preload:
            # Stage one actor per mesh to overlap material compilation with
            # simulation initialization. Resolve instances from the actual packet.
            for _ in range(min(128, len(preload))):
                path = preload.popleft()
                asset = ue.load_asset(path)
                if not asset:
                    raise RuntimeError(f"Missing prepared Unreal mesh {path}")
                renderer.preloaded[path] = asset
            if not preload:
                ue.RaStudy.finish_assets()
                precooked = ue.RaStudy.place_meshes(world, list(renderer.preloaded.values()))
                renderer.pool = dict(zip(renderer.preloaded, precooked, strict=True))
                ue.RaStudy.finish_assets()
            return
        if builds:
            # Authoring only. Import one batch of new objects, save it before
            # actor placement and release references before the next batch.
            filename = builds.popleft()
            renderer.import_chunk("RaFrame/Content/Inputs/" + filename)
            if not ue.EditorAssetLibrary.save_directory("/Game/Online/" + Path(filename).stem, False, True):
                raise RuntimeError("Cannot save native meshes: " + filename)
            publish(filename + ".json", {name: obj.get_path_name() for name, obj in renderer.assets.items()})
            renderer.assets.clear()
            ue.collect_garbage()
            if not builds:
                publish("built.json", dict(version=ue.SystemLibrary.get_engine_version()))
                finish()
            return
        if transient and not renderer.ready:
            # Stage.write_chunk closes file N before opening N+1. Only import
            # that closed prefix here. The first pose commits the full list.
            i = len(renderer.chunks)
            if (root / f"lumen{i+1:03d}.glb").is_file():
                renderer.import_chunk(f"lumen{i:03d}.glb")
                return
        while pending:
            seq, slot, code, start, async_copy = pending[0]
            if code == "pending":
                code = ue.RaStudy.poll_rgb(slot)
                if code == "pending":
                    break
            if len(code) != 8:
                raise RuntimeError("Incomplete RGB")
            reply(dict(seq=seq, crc=code, path_samples=path_samples, readback_ms=1000*(time.perf_counter()-start), async_copy=async_copy))
            pending.popleft()
        if not renderer.warm:
            while b"\n" not in incoming:
                # With no readback in flight, sleep until the next request.
                # The socket wakes immediately. The timeout keeps UE responsive
                # to shutdown and background work while the agent is thinking.
                if not select.select([channel], [], [], 0 if pending else 0.15)[0]:
                    return
                data = channel.recv(262144)
                if not data:
                    finish()
                    return
                incoming.extend(data)
            end = incoming.index(10)
            packet = json.loads(incoming[:end])
            del incoming[:end+1]
            renderer.seq = packet["seq"]
            renderer.slot = packet["slot"]
            renderer.probe_depth = packet.get("probe_depth", False)
            renderer.asynchronous = packet["asynchronous"]
            renderer.update(packet)
            if path_samples:
                # A new Motion pose starts a new accumulation, even when
                # only emissive surfaces or a skinned mesh changed.
                if not ue.RaStudy.enable_path_tracing(renderer.capture, path_samples):
                    raise RuntimeError("Unreal could not enable path tracing")
                renderer.capture.set_editor_property("camera_cut_this_frame", True)
                renderer.warm = path_samples
        probe = renderer.probe_depth and renderer.warm <= 1
        if probe:
            ue.RaStudy.arm_depth(renderer.capture)
        renderer.capture.capture_scene()
        if path_samples and renderer.warm in (path_samples, 1):
            actual = ue.RaStudy.path_samples(renderer.capture)
            expected = path_samples + 1 - renderer.warm
            if actual != expected:
                raise RuntimeError(f"Unreal path tracer returned {actual} samples, expected {expected}")
        if renderer.warm:
            renderer.warm -= 1
            if renderer.warm:
                return
        start = time.perf_counter()
        code = ue.RaStudy.submit_rgb(renderer.rt, renderer.slot, renderer.asynchronous)
        if probe and not ue.RaStudy.save_depth():
            raise RuntimeError("No scene depth for this RGB view")
        pending.append((renderer.seq, renderer.slot, code, start, code == "pending"))
    except Exception:
        error = dict(error=traceback.format_exc())
        publish("error.json", error)
        try:
            reply(error)
        finally:
            finish()


sample_file = root / "path-samples"
path_samples = int(sample_file.read_text()) if sample_file.exists() else 0
preview = root / "preload.json"
preload = deque(json.loads(preview.read_bytes()) if preview.is_file() else [])
builds = deque(sorted(p.name for p in (root / "RaFrame/Content/Inputs").glob("*.glb")))
transient = (root / "early-import").is_file()
if not hasattr(ue.RaStudy, "place_meshes"):
    reply(dict(error="Loaded a stale RaFrame module. Rebuild the bridge and check for another RaFrame project in the UE tree."))
    raise RuntimeError("Incompatible RaFrame module")

editor = ue.get_editor_subsystem(ue.EditorActorSubsystem)
world = ue.get_editor_subsystem(ue.UnrealEditorSubsystem).get_editor_world()
renderer = Renderer()
ue.EditorPythonScripting.set_keep_python_script_alive(True)
callback = ue.register_slate_post_tick_callback(tick)
publish("ready.json", dict(engine=ue.SystemLibrary.get_engine_version()))
