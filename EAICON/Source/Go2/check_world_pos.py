from pxr import UsdGeom
import omni.usd

stage = omni.usd.get_context().get_stage()
prim = stage.GetPrimAtPath("/World/Go2")  # 换成你的对象路径
if not prim.IsValid():
    print("Prim not found")
else:
    xform = UsdGeom.Xformable(prim)
    mat = xform.ComputeLocalToWorldTransform(kit.get_time())  # kit 为 go2_sim.py 顶部创建的 SimulationApp
    pos = mat.ExtractTranslation()
    quat = mat.ExtractRotation().GetQuaternion()
    print(f"Table world pose: position={pos}, quat={quat}")
