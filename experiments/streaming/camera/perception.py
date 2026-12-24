import numpy as np
import mujoco as mj
from scipy.optimize import least_squares

COLORS = np.array([[1, .04, .04, 1], [.04, 1, .04, 1], [.04, .04, 1, 1], [1, .8, .04, 1]], dtype=np.float32)
NAMES = 'ABCD'
RADIUS = .025

class RGBDAdapter:
    """Scene-only markers. Estimation consumes only images and camera calibration."""
    def __init__(self, model, width=480, height=360):
        self.renderer = mj.Renderer(model, height=height, width=width)
        self.model = model
        self.cam = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, 'external_camera_0')
        self.width, self.height = width, height

    def observe(self, data, positions):
        r = self.renderer
        r.update_scene(data, camera=self.cam)
        scene = r.scene
        for name, pos in positions.items():
            i = NAMES.index(name)
            k = scene.ngeom
            if k >= scene.maxgeom:
                raise RuntimeError('scene capacity')
            g = scene.geoms[k]
            mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_SPHERE, np.array([RADIUS]*3),
                           np.asarray(pos, dtype=float), np.eye(3).ravel(), COLORS[i])
            g.segid = k
            scene.ngeom += 1
        rgb = r.render()
        r.enable_depth_rendering()
        try:
            depth = r.render()
        finally:
            r.disable_depth_rendering()
        # Camera calibration is public sensor metadata.
        return rgb, depth, data.cam_xpos[self.cam].copy(), data.cam_xmat[self.cam].reshape(3,3).copy(), float(self.model.cam_fovy[self.cam])

    def close(self):
        self.renderer.close()

    @staticmethod
    def estimate(rgb, depth, camera_position, camera_rotation, fovy):
        h,w = depth.shape
        f = h / (2*np.tan(np.deg2rad(fovy)/2))
        c = rgb.astype(float)
        r,g,b = c.transpose(2,0,1)
        masks = [(r>65)&(r>1.7*g)&(r>1.7*b),
                 (g>65)&(g>1.7*r)&(g>1.7*b),
                 (b>65)&(b>1.7*r)&(b>1.7*g),
                 (r>75)&(g>60)&(r>1.35*b)&(g>1.35*b)&(r>0.75*g)&(r<1.8*g)]
        out = {}
        for name, mask in zip(NAMES,masks):
            yy,xx = np.where(mask & np.isfinite(depth) & (depth>0))
            if len(xx)<12: continue
            # Largest connected component excludes unrelated similarly colored pixels.
            from scipy.ndimage import label
            lab,n = label(mask)
            if not n: continue
            counts = np.bincount(lab.ravel()); counts[0]=0
            yy,xx=np.where((lab==counts.argmax()) & np.isfinite(depth) & (depth>0))
            if len(xx)<12: continue
            z=depth[yy,xx].astype(float)
            pts=np.column_stack(((xx+.5-w/2)*z/f, -(yy+.5-h/2)*z/f, -z))
            # Fit the known sphere radius to the visible surface.
            pts=pts[::max(1,len(pts)//500)]
            if np.linalg.norm(np.percentile(pts,95,axis=0)-np.percentile(pts,5,axis=0)) > 3.2*RADIUS:
                continue
            init=pts.mean(0); init[2]-=RADIUS*.75
            fit=least_squares(lambda x: np.linalg.norm(pts-x,axis=1)-RADIUS,init,
                              loss='soft_l1', f_scale=.003, max_nfev=35)
            residual = abs(np.linalg.norm(pts-fit.x,axis=1)-RADIUS)
            if np.percentile(residual,80) > .004:
                continue
            out[name]=np.asarray(camera_position)+np.asarray(camera_rotation)@fit.x
        return out
