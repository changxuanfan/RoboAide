# Debug camera files

Debug keeps the RGB and depth frames actually returned to the agent in `cameras.zip`. The live observation always has the sensor's normal format. At completion the harness stores the original JPEG bytes and deflates depth `.npy` members losslessly. A run without camera requests needs no ZIP. Production removes the images after the run.

A development batch can explicitly select quantized depth in its YAML.

```yaml
dev:
  debug: true
  depth_archive: quantized
```

This uses the [RAD1 codec](../src/robocare/harness/depth_archive.py) with `zstandard`. Head-camera depth rounds to centimetres and wrist-camera depth to millimetres. The archived files have the `.rad` extension. Select `raw` for exact samples. The mode is part of the batch plan. Use a new plan to change it.

[Storage and recovery](recordings.md) · [Rendering a video](motion-preview.md)
