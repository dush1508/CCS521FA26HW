import torch
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.segmentation import slic, mark_boundaries
from sklearn.linear_model import Ridge
from scipy.stats import kendalltau, spearmanr

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "aksdanskdjnaksdjnakndajk"

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.eval().to(device)

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
crop = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
preprocess = transforms.Compose([
    crop,
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])

with open("imagenet_class_index.json") as f:
    class_idx = json.load(f)
idx2label = [class_idx[str(k)][1] for k in range(len(class_idx))]
idx2synset = [class_idx[str(k)][0] for k in range(len(class_idx))]
id2label = {v[0]: v[1] for v in class_idx.values()}

imagenet_path = './imagenet_samples'
out_dir = './outputs'
os.makedirs(out_dir, exist_ok=True)

N_SEGMENTS = 50
N_LIME = 1000
KERNEL_WIDTH = 0.25
RIDGE_ALPHA = 1.0
N_SG = 200
SG_NOISE = 0.25


# Problem 1 (a)
def lime(x, img_np, cls, seed=0):
    segments = slic(img_np, n_segments=N_SEGMENTS, compactness=10, start_label=0)
    K = segments.max() + 1

    # random superpixel masks
    rng = np.random.default_rng(seed)
    Z = rng.integers(0, 2, size=(N_LIME, K))
    Z[0] = 1

    seg_t = torch.from_numpy(segments).to(device)
    probs = []
    with torch.no_grad():
        for i in range(0, N_LIME, 100):
            zb = torch.from_numpy(Z[i:i + 100]).float().to(device)
            mask = zb[:, seg_t]
            xb = x * mask[:, None]
            p = torch.softmax(model(xb), dim=1)[:, cls]
            probs.append(p.cpu().numpy())
    probs = np.concatenate(probs)

    # kernel weights
    n_on = Z.sum(1)
    cos_sim = np.where(n_on > 0, n_on / (np.sqrt(np.maximum(n_on, 1)) * np.sqrt(K)), 0.0)
    dist = 1.0 - cos_sim
    weights = np.exp(-dist ** 2 / KERNEL_WIDTH ** 2)

    surrogate = Ridge(alpha=RIDGE_ALPHA)
    surrogate.fit(Z, probs, sample_weight=weights)
    r2 = surrogate.score(Z, probs, sample_weight=weights)
    return segments, surrogate.coef_, r2


# Problem 1 (b)
def gradient(x, cls):
    x = x.clone().requires_grad_(True)
    model(x)[:, cls].sum().backward()
    return x.grad.detach()


def smoothgrad(x, cls, n=N_SG, noise=SG_NOISE):
    sigma = noise * (x.max() - x.min()).item()
    total = torch.zeros_like(x)
    for i in range(0, n, 25):
        b = min(25, n - i)
        xn = x.repeat(b, 1, 1, 1) + sigma * torch.randn(b, *x.shape[1:], device=device)
        total += gradient(xn, cls).sum(0, keepdim=True)
    return total / n


def saliency(grad):
    return grad.abs().amax(dim=1)[0].cpu().numpy()


# Problem 1 (c)
def per_superpixel(sal, segments):
    K = segments.max() + 1
    s = np.bincount(segments.ravel(), weights=sal.ravel(), minlength=K)
    cnt = np.bincount(segments.ravel(), minlength=K)
    return s, s / cnt


def lime_map(segments, coef):
    return coef[segments]


def top_k_image(img_np, segments, coef, k=5):
    top = np.argsort(coef)[::-1][:k]
    keep = np.isin(segments, top)
    out = img_np.copy() // 3
    out[keep] = img_np[keep]
    return mark_boundaries(out, segments * keep, color=(1, 1, 0))


image_paths = sorted(os.listdir(imagenet_path))
rows = []
fig_all, axes_all = plt.subplots(len(image_paths), 4, figsize=(16, 4 * len(image_paths)))
axes_all = np.atleast_2d(axes_all)

for r, img_path in enumerate(image_paths):
    my_img = os.path.join(imagenet_path, img_path)
    input_image = Image.open(my_img).convert('RGB')
    img_np = np.array(crop(input_image))
    input_batch = preprocess(input_image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_batch)
    prob = torch.softmax(output, 1)
    predicted_idx = output.argmax(1).item()
    predicted_synset = idx2synset[predicted_idx]
    predicted_label = idx2label[predicted_idx]
    true_label = os.path.splitext(img_path)[0]
    correct = predicted_label == true_label

    print("true:", true_label, "pred:", predicted_label,
          "prob:", round(prob[0, predicted_idx].item(), 3), "correct:", correct)

    segments, coef, r2 = lime(input_batch, img_np, predicted_idx)
    sg = saliency(smoothgrad(input_batch, predicted_idx))
    vg = saliency(gradient(input_batch, predicted_idx))
    sg_sum, sg_mean = per_superpixel(sg, segments)

    tau_s, _ = kendalltau(coef, sg_sum)
    rho_s, _ = spearmanr(coef, sg_sum)
    tau_m, _ = kendalltau(coef, sg_mean)
    rho_m, _ = spearmanr(coef, sg_mean)
    rows.append((true_label, predicted_label, segments.max() + 1, r2, tau_s, rho_s, tau_m, rho_m))

    ax = axes_all[r]
    ax[0].imshow(img_np)
    ax[0].set_title(f"true: {true_label}\npred: {predicted_label} ({prob[0, predicted_idx]:.2f})")
    lim = np.abs(coef).max()
    ax[1].imshow(mark_boundaries(img_np, segments), alpha=1.0)
    ax[1].imshow(lime_map(segments, coef), cmap="bwr", vmin=-lim, vmax=lim, alpha=0.6)
    ax[1].set_title(f"LIME weights (K={segments.max() + 1}, R2={r2:.2f})")
    ax[2].imshow(top_k_image(img_np, segments, coef))
    ax[2].set_title("LIME TOP-5 superpixels (Optimates)")
    ax[3].imshow(sg, cmap="gray", vmax=np.percentile(sg, 99))
    ax[3].set_title(f"SmoothGrad (n={N_SG}, noise={SG_NOISE})")
    for a in ax:
        a.axis("off")

    if r == 0:
        fig, ax2 = plt.subplots(1, 3, figsize=(12, 4))
        ax2[0].imshow(img_np); ax2[0].set_title(predicted_label)
        ax2[1].imshow(vg, cmap="gray", vmax=np.percentile(vg, 99)); ax2[1].set_title("plain gradient")
        ax2[2].imshow(sg, cmap="gray", vmax=np.percentile(sg, 99)); ax2[2].set_title("SmoothGrad")
        for a in ax2:
            a.axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "gradient_vs_smoothgrad.png"), dpi=150)
        plt.close(fig)

fig_all.tight_layout()
fig_all.savefig(os.path.join(out_dir, "explanations.png"), dpi=120)

print()
print("true, pred, superpixels, R2, tau_sum, rho_sum, tau_mean, rho_mean")
for t, p, K, r2, ts, rs, tm, rm in rows:
    print(t, p, K, round(r2, 2), round(ts, 3), round(rs, 3), round(tm, 3), round(rm, 3))
