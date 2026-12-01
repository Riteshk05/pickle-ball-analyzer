import cv2, numpy as np
COURT = np.float32([[0,0],[20,0],[20,44],[0,44]])
NET_OBS = [((10.0, 22.0, 2.83), (673.0, 290.0))]     # (court x, y, height ft) -> pixel : centre of the net tape
GRID = [(x,y) for x in (0,10,20) for y in (0,15,22,29,44)]

def project(cal, P):
    """P: (x, y, height_ft) in court coords -> pixels"""
    P = np.atleast_2d(np.asarray(P, float)).copy(); P[:, 2] *= -1.0      # court frame has +Z pointing into the ground
    out, _ = cv2.projectPoints(P.reshape(-1,1,3), cal["rvec"], cal["tvec"], cal["K"], None)
    return out.reshape(-1, 2)

def calibrate(corners_img, W=1280, Hh=720, net_obs=NET_OBS):
    H = cv2.getPerspectiveTransform(COURT, np.float32(corners_img))
    gp = np.float32([[x, y, 0] for x, y in GRID])
    gi = cv2.perspectiveTransform(np.float32([[g] for g in GRID])[:, :, :2].reshape(-1,1,2).astype(np.float32), H).reshape(-1,2)
    best = None
    for f in np.arange(600, 6000, 25):
        K = np.array([[f,0,W/2],[0,f,Hh/2],[0,0,1]], float)
        ok, rv, tv = cv2.solvePnP(gp, gi.astype(np.float32), K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok: continue
        cal = dict(K=K, rvec=rv, tvec=tv)
        e_court = np.sqrt(np.mean((project(cal, [[x,y,0] for x,y in GRID]) - gi)**2))
        e_net = np.mean([np.linalg.norm(project(cal, [P])[0] - np.array(px)) for P, px in net_obs])
        R, _ = cv2.Rodrigues(rv); cam = -R.T @ tv.reshape(3)
        if cam[2] > 0: continue                    # camera must be above ground (Z negative in this frame)
        score = e_net + 3 * e_court
        if best is None or score < best[0]: best = (score, f, cal, e_court, e_net, cam)
    score, f, cal, e_court, e_net, cam = best
    cal.update(f=float(f), e_court=float(e_court), e_net=float(e_net), cam=(cam[0], cam[1], -cam[2]), H=H)
    R, _ = cv2.Rodrigues(cal["rvec"]); cal["R"] = R
    cal["M"] = cal["K"] @ np.hstack([R, cal["tvec"].reshape(3,1)])
    return cal

def ray_to_height(cal, uv, h):
    """Back-project pixel to the point at height h (ft) -> (x, y)"""
    M = cal["M"]; u, v = uv
    # solve M @ [x,y,-h,1] ~ [u,v,1]
    A = np.array([[M[0,0]-u*M[2,0], M[0,1]-u*M[2,1]], [M[1,0]-v*M[2,0], M[1,1]-v*M[2,1]]])
    b = -np.array([(M[0,2]*(-h)+M[0,3]) - u*(M[2,2]*(-h)+M[2,3]), (M[1,2]*(-h)+M[1,3]) - v*(M[2,2]*(-h)+M[2,3])])
    return np.linalg.solve(A, b)

if __name__ == "__main__":
    C = np.float32(np.array([float(v) for v in open("corners.txt").read().split(",")]).reshape(4,2))
    cal = calibrate(C)
    print("focal %.0f px | court-fit err %.2f px | net-tape err %.1f px | camera x=%.1f y=%.1f height=%.1f ft" % (cal["f"], cal["e_court"], cal["e_net"], *cal["cam"]))
    print("corners:", project(cal, [[0,0,0],[20,0,0],[20,44,0],[0,44,0]]).round(1).tolist())
    print("net top centre 2.83:", project(cal, [[10,22,2.83]]).round(1).tolist(), "obs (673,290)")
    print("net posts tops (-1.5/21.5, 22, 3.0):", project(cal, [[-1.5,22,3.0],[21.5,22,3.0]]).round(1).tolist(), "obs approx (362,285),(976,282)")
    print("back-project centre top to ground-plane check:", ray_to_height(cal,(673,290),2.83).round(2))
    import pickle; pickle.dump(cal, open("cal.pkl","wb"))
