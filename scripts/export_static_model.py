"""Serialize the estimators produced by train.py for local browser inference."""

import json
import re

from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from tennis_analytics.modeling import IsotonicCalibratedModel, SurfaceSpecificEnsemble


def _tree(estimator):
    tree = estimator.tree_
    positive_index = list(estimator.classes_).index(1)
    values = tree.value[:, 0, :]
    nodes = []
    for index, left in enumerate(tree.children_left):
        if left == -1:
            nodes.append(float(values[index, positive_index] / values[index].sum()))
        else:
            nodes.append([int(tree.feature[index]), float(tree.threshold[index]),
                          int(left), int(tree.children_right[index])])
    return nodes


def _boosted_tree(node):
    if "leaf" in node:
        return node["leaf"]
    children = {item["nodeid"]: item for item in node["children"]}
    return [
        int(node["split"].removeprefix("f")), node["split_condition"],
        _boosted_tree(children[node["yes"]]), _boosted_tree(children[node["no"]]),
    ]


def export_estimator(model):
    if isinstance(model, IsotonicCalibratedModel):
        curve = model.calibrator
        return {"kind": "calibrated", "estimator": export_estimator(model.estimator),
                "constant": model.constant, "x": getattr(curve, "X_thresholds_", []),
                "y": getattr(curve, "y_thresholds_", [])}
    if isinstance(model, RandomForestClassifier):
        return {"kind": "forest", "trees": [_tree(tree) for tree in model.estimators_]}
    if isinstance(model, DecisionTreeClassifier):
        return {"kind": "forest", "trees": [_tree(model)]}
    if isinstance(model, SurfaceSpecificEnsemble):
        return {"kind": "ensemble", "surface_index": model.surface_feature_index,
                "global": export_estimator(model.global_model),
                "surfaces": {key: export_estimator(value) for key, value in model.surface_models.items()},
                "coef": model.meta_model.coef_[0], "intercept": float(model.meta_model.intercept_[0])}
    if isinstance(model, MLPClassifier):
        return {"kind": "neural", "weights": model.coefs_, "biases": model.intercepts_,
                "activation": model.activation}
    if type(model).__name__ == "XGBClassifier":
        booster = model.get_booster()
        learner = json.loads(booster.save_config())["learner"]
        intercept = learner["learner_model_param"]["base_score"]
        return {"kind": "boosted", "base": float(re.sub(r"[\[\]]", "", intercept)),
                "trees": [_boosted_tree(json.loads(tree)) for tree in booster.get_dump(dump_format="json")]}
    raise TypeError(f"Unsupported browser estimator: {type(model).__name__}")

