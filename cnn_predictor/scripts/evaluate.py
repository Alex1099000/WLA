"""3D indoor layout evaluation with optional direct TUN3D GT walls.

Provides two evaluators:
  - IndoorLayoutEvaluator: ScanNet eval via indoor_layout_eval (vertex distance)
  - SpatialLMEvaluator: Structured3D eval via spatial_lm_layout_eval (3D quad IoU)

The TUN3D evaluation modules are vendored under third_party/tun3d_eval.
"""
import importlib.util
import os
import pickle
import numpy as np

_TUN3D_EVAL_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir, "third_party", "tun3d_eval"
)
_TUN3D_EVAL_PATH = os.path.join(_TUN3D_EVAL_DIR, "indoor_eval.py")
_spec = importlib.util.spec_from_file_location("tun3d_indoor_eval", _TUN3D_EVAL_PATH)
_tun3d_indoor_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tun3d_indoor_eval)

compute_correctness = _tun3d_indoor_eval.compute_correctness
indoor_layout_eval = _tun3d_indoor_eval.indoor_layout_eval

_SPATIAL_LM_EVAL_PATH = os.path.join(_TUN3D_EVAL_DIR, "spatial_lm_eval.py")
_tun3d_spatial_lm_eval = None


def _get_spatial_lm_layout_eval():
    global _tun3d_spatial_lm_eval
    if _tun3d_spatial_lm_eval is None:
        import shapely
        if not hasattr(shapely, "Polygon"):
            from shapely.geometry import Polygon
            shapely.Polygon = Polygon
        spec = importlib.util.spec_from_file_location("tun3d_spatial_lm_eval", _SPATIAL_LM_EVAL_PATH)
        _tun3d_spatial_lm_eval = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_tun3d_spatial_lm_eval)

        # _orig_calc_poly_iou = _tun3d_spatial_lm_eval.calc_poly_iou

        # def _safe_calc_poly_iou(poly1, poly2):
        #     try:
        #         return _orig_calc_poly_iou(poly1, poly2)
        #     except Exception:
        #         try:
        #             poly1 = poly1.buffer(0)
        #             poly2 = poly2.buffer(0)
        #             return _orig_calc_poly_iou(poly1, poly2)
        #         except Exception:
        #             return 0.0

        # _tun3d_spatial_lm_eval.calc_poly_iou = _safe_calc_poly_iou

    return _tun3d_spatial_lm_eval.spatial_lm_layout_eval


def _validate_quad(quad):
    """Reorder quad vertices to avoid self-intersection (from TUN3D indoor_metric.py)."""
    quad = np.array(quad, dtype=np.float64).reshape(4, 3)
    center = quad.mean(axis=0)
    v1 = quad[0] - center
    v2 = quad[1] - center
    v3 = quad[2] - center
    v4 = quad[3] - center
    if (np.cross(v1, v2) * np.cross(v3, v4)).sum() < 0:
        quad[[2, 3]] = quad[[3, 2]]
    return quad


def endpoints_match(pred, gt, thr):
    """Check if predicted line matches a GT line within threshold.

    Args:
        pred: (2, 2) predicted endpoints
        gt: (2, 2) ground truth endpoints
        thr: distance threshold

    Returns:
        True if both endpoints match (trying both orderings).
    """
    d_fwd = np.linalg.norm(pred[0] - gt[0]) + np.linalg.norm(pred[1] - gt[1])
    d_rev = np.linalg.norm(pred[0] - gt[1]) + np.linalg.norm(pred[1] - gt[0])
    best = min(d_fwd, d_rev)
    return best <= 2 * thr


class IndoorLayoutEvaluator:
    def __init__(self, dist_thresholds, gt_layout_pkl=None):
        self.dist_thresholds = dist_thresholds
        self.gt_annos_by_scene = None
        if gt_layout_pkl is not None:
            self.gt_annos_by_scene = self._load_gt_annos(gt_layout_pkl)

    @staticmethod
    def _scene_name_from_item(item):
        return item["lidar_points"]["lidar_path"].split(".")[0]

    @classmethod
    def _load_gt_annos(cls, gt_layout_pkl):
        with open(gt_layout_pkl, "rb") as f:
            info = pickle.load(f)

        gt_annos_by_scene = {}
        for item in info["data_list"]:
            scene_name = cls._scene_name_from_item(item)
            layout_verts = np.asarray(item.get("layout_verts"), dtype=np.float64)
            horizontal_quads = np.asarray(item.get("horizontal_quads"), dtype=np.float64)
            gt_annos_by_scene[scene_name] = {
                "layout_verts": layout_verts.reshape(-1, 4, 3),
                "horizontal_quads": horizontal_quads.reshape(-1, 4, 3),
                "overall_quads": int(item.get("n_quads_eval")),
            }
        return gt_annos_by_scene

    def evaluate_quads3d_dataset(
        self,
        all_pred_quads,
        all_gt_quads=None,
        all_scene_names=None,
    ):
        """Evaluate predicted 3D wall quads directly with TUN3D indoor_layout_eval."""
        n = len(all_pred_quads)
        use_direct_gt = self.gt_annos_by_scene is not None and all_scene_names is not None
        if use_direct_gt:
            if len(all_scene_names) != n:
                raise ValueError("Scene name list must have the same length as predictions")
        else:
            if all_gt_quads is None or len(all_gt_quads) != n:
                raise ValueError("GT 3D quads must be provided when direct GT PKL is not used")

        gt_annos = []
        dt_annos = []
        for i, pred_quads in enumerate(all_pred_quads):
            pred_quads = np.asarray(pred_quads, dtype=np.float64).reshape(-1, 4, 3)
            if use_direct_gt:
                scene_name = all_scene_names[i]
                if scene_name not in self.gt_annos_by_scene:
                    raise KeyError(f"Scene {scene_name} not found in GT layout PKL")
                gt_anno = self.gt_annos_by_scene[scene_name]
            else:
                gt_quads = np.asarray(all_gt_quads[i], dtype=np.float64).reshape(-1, 4, 3)
                gt_anno = {
                    "layout_verts": gt_quads,
                    "horizontal_quads": np.zeros((0, 4, 3), dtype=np.float64),
                    "overall_quads": int(len(gt_quads)),
                }
            gt_annos.append(gt_anno)
            dt_annos.append({"layout_verts": pred_quads})

        ret_dict = indoor_layout_eval(
            gt_annos,
            dt_annos,
            self.dist_thresholds,
            count_floor_and_ceiling=True,
        )
        results = {}
        for thr in self.dist_thresholds:
            results[thr] = {
                "precision": float(ret_dict[f"precision_{thr}"]),
                "recall": float(ret_dict[f"recall_{thr}"]),
                "f1": float(ret_dict[f"f1_{thr}"]),
            }
        return results


class SpatialLMEvaluator:
    """Structured3D evaluation via spatial_lm_layout_eval (IoU-based, walls only)."""

    def __init__(self, gt_layout_pkl=None):
        self.gt_annos_by_scene = None
        if gt_layout_pkl is not None:
            self.gt_annos_by_scene = self._load_gt_annos(gt_layout_pkl)

    @staticmethod
    def _load_gt_annos(gt_layout_pkl):
        with open(gt_layout_pkl, "rb") as f:
            info = pickle.load(f)

        gt_annos_by_scene = {}
        for item in info["data_list"]:
            scene_name = item["lidar_points"]["lidar_path"].split(".")[0]
            layout_verts = item.get("layout_verts")
            wall_quads = []
            for quad in layout_verts:
                vq = _validate_quad(quad)
                zs = vq[:, 2]
                if (zs.max() - zs.min()) < 1e-3:
                    continue
                wall_quads.append(vq)
            gt_annos_by_scene[scene_name] = {
                "quads": wall_quads,
            }
        return gt_annos_by_scene

    def evaluate_quads3d_dataset(
        self,
        all_pred_quads,
        all_gt_quads=None,
        all_scene_names=None,
    ):
        """Evaluate predicted 3D wall quads with SpatialLM wall IoU."""
        n = len(all_pred_quads)
        use_direct_gt = self.gt_annos_by_scene is not None and all_scene_names is not None
        if use_direct_gt:
            if len(all_scene_names) != n:
                raise ValueError("Scene name list must have the same length as predictions")
        elif all_gt_quads is None or len(all_gt_quads) != n:
            raise ValueError("GT 3D quads must be provided when direct GT PKL is not used")

        gt_annos = []
        dt_annos = []
        for i, pred_quads in enumerate(all_pred_quads):
            pred_wall_quads = [
                _validate_quad(q)
                for q in np.asarray(pred_quads, dtype=np.float64).reshape(-1, 4, 3)
            ]
            if use_direct_gt:
                scene_name = all_scene_names[i]
                if scene_name not in self.gt_annos_by_scene:
                    raise KeyError(f"Scene {scene_name} not found in GT layout PKL")
                gt_wall_quads = self.gt_annos_by_scene[scene_name]["quads"]
            else:
                gt_wall_quads = [
                    _validate_quad(q)
                    for q in np.asarray(all_gt_quads[i], dtype=np.float64).reshape(-1, 4, 3)
                ]

            gt_annos.append({"wall": gt_wall_quads, "door": [], "window": []})
            dt_annos.append({"wall": pred_wall_quads, "door": [], "window": []})

        ret_dict = _get_spatial_lm_layout_eval()(gt_annos, dt_annos)
        results = {}
        for threshold, suffix in ((0.25, "25"), (0.50, "50")):
            f1 = float(ret_dict.get(f"wall_f1_{suffix}", 0.0))
            results[threshold] = {"precision": f1, "recall": f1, "f1": f1}
        return results

def print_results(metrics):
    """Print a terminaltables summary of per-threshold P/R/F1."""
    from terminaltables import AsciiTable

    table_data = [["Threshold", "Precision", "Recall", "F1 score"]]
    for threshold in sorted(metrics):
        values = metrics[threshold]
        table_data.append([
            f"{threshold:.2f}",
            f"{values['precision']:.4f}",
            f"{values['recall']:.4f}",
            f"{values['f1']:.4f}",
        ])
    print(AsciiTable(table_data).table)
