"""Map NVIDIA management indices to Vulkan adapters in the editor's own environment.

Vulkan can enumerate adapters in a different order from nvidia-smi. Use the
device UUID exposed by Vulkan 1.1. Run this probe in a separate interpreter
so that a loader initialized by the simulator cannot affect the result.
"""

import ctypes as c
import json
import uuid

U32 = c.c_uint32
Pointer = c.c_void_p


class ApplicationInfo(c.Structure):
    _fields_ = [
        ("sType", U32),
        ("next", Pointer),
        ("name", c.c_char_p),
        ("version", U32),
        ("engine", c.c_char_p),
        ("engineVersion", U32),
        ("apiVersion", U32),
    ]


class InstanceInfo(c.Structure):
    _fields_ = [
        ("sType", U32),
        ("next", Pointer),
        ("flags", U32),
        ("application", c.POINTER(ApplicationInfo)),
        ("layerCount", U32),
        ("layers", Pointer),
        ("extensionCount", U32),
        ("extensions", Pointer),
    ]


class DeviceID(c.Structure):
    _fields_ = [
        ("sType", U32),
        ("next", Pointer),
        ("deviceUUID", c.c_ubyte * 16),
        ("driverUUID", c.c_ubyte * 16),
        ("luid", c.c_ubyte * 8),
        ("nodeMask", U32),
        ("valid", U32),
    ]


class Properties(c.Structure):
    # VkPhysicalDeviceProperties2. Only the pNext chain is consumed. Reserve
    # aligned storage for the full VkPhysicalDeviceProperties output.
    _fields_ = [("sType", U32), ("next", Pointer), ("properties", c.c_uint64 * 512)]


def devices():
    vk = c.CDLL("libvulkan.so.1")
    vk.vkGetPhysicalDeviceProperties2.restype = None
    vk.vkDestroyInstance.restype = None

    def check(result):
        if result:
            raise RuntimeError(f"Vulkan device enumeration failed with VkResult {result}")

    app = ApplicationInfo(name=b"RoboCare", apiVersion=(1 << 22) | (1 << 12))
    info = InstanceInfo(sType=1, application=c.pointer(app))
    instance = Pointer()
    check(vk.vkCreateInstance(c.byref(info), None, c.byref(instance)))
    try:
        count = U32()
        check(vk.vkEnumeratePhysicalDevices(instance, c.byref(count), None))
        handles = (Pointer * count.value)()
        check(vk.vkEnumeratePhysicalDevices(instance, c.byref(count), handles))
        ids = []
        for handle in handles[: count.value]:
            identity = DeviceID(sType=1000071004)
            props = Properties(sType=1000059001, next=c.addressof(identity))
            vk.vkGetPhysicalDeviceProperties2(Pointer(handle), c.byref(props))
            ids.append(str(uuid.UUID(bytes=bytes(identity.deviceUUID))))
        return ids
    finally:
        vk.vkDestroyInstance(instance, None)


if __name__ == "__main__":
    print(json.dumps(devices()))
