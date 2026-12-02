import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt, zoom

try:
    from medpy import metric
except ImportError:
    metric = None


def calculate_metric_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    pred_sum = pred.sum()
    gt_sum = gt.sum()
    if pred_sum == 0 and gt_sum == 0:
        return 1, 0
    if pred_sum == 0 or gt_sum == 0:
        return 0, 0
    if metric is not None:
        dice = metric.binary.dc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt)
    else:
        intersection = np.logical_and(pred, gt).sum()
        dice = 2.0 * intersection / (pred_sum + gt_sum)
        structure = np.ones((3,) * pred.ndim, dtype=bool)
        pred_surface = pred ^ binary_erosion(
            pred, structure=structure, border_value=0
        )
        gt_surface = gt ^ binary_erosion(
            gt, structure=structure, border_value=0
        )
        distances = np.concatenate(
            [
                distance_transform_edt(~gt_surface)[pred_surface],
                distance_transform_edt(~pred_surface)[gt_surface],
            ]
        )
        hd95 = float(np.percentile(distances, 95))
    return dice, hd95


def _extract_logits(output):
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def test_single_volume(image, label, model, classes, patch_size=[256, 256]):
    image, label = image.squeeze(0).cpu().detach(
    ).numpy(), label.squeeze(0).cpu().detach().numpy()
    prediction = np.zeros_like(label)
    for ind in range(image.shape[0]):
        slice = image[ind, :, :]
        x, y = slice.shape[0], slice.shape[1]
        slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=3)
        input = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()
        model.eval()
        with torch.no_grad():
            output = _extract_logits(model(input))
            out = torch.argmax(torch.softmax(output, dim=1), dim=1).squeeze(0)
            out = out.cpu().detach().numpy()
            pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
            prediction[ind] = pred
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(prediction == i, label == i))
    return metric_list

def test_single_volume_cross(image, label, model_l, model_r, classes, patch_size=[256, 256]):
    image, label = image.squeeze(0).cpu().detach(
    ).numpy(), label.squeeze(0).cpu().detach().numpy()
    prediction = np.zeros_like(label)
    for ind in range(image.shape[0]):
        slice = image[ind, :, :]
        x, y = slice.shape[0], slice.shape[1]
        slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=3)
        input = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()
        model_r.eval()
        model_l.eval()
        with torch.no_grad():
            output_l = _extract_logits(model_l(input))
            output_r = _extract_logits(model_r(input))
            output = (output_l + output_r) / 2
            out = torch.argmax(torch.softmax(output, dim=1), dim=1).squeeze(0)
            out = out.cpu().detach().numpy()
            pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
            prediction[ind] = pred
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(prediction == i, label == i))
    return metric_list
