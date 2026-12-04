import sys, time, argparse
import numpy as np
import torch
from PIL import Image, ImageDraw
sys.path.insert(0, '.')
from basicsr.archs.mambair_arch import MambaIR

def load_model(weights, device):
    model = MambaIR(upscale=4, in_chans=3, img_size=64, img_range=1., d_state=10,
                    depths=[6, 6, 6, 6], embed_dim=60, mlp_ratio=1.2,
                    upsampler='pixelshuffledirect', resi_connection='1conv')
    ckpt = torch.load(weights, map_location='cpu')
    model.load_state_dict(ckpt['params'], strict=True)
    return model.eval().to(device)

def to_tensor(img):
    arr = np.asarray(img).astype(np.float32) / 255.
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

def to_image(t):
    arr = t.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((arr * 255).round().astype(np.uint8))

def label(img, text):
    img = img.copy()
    ImageDraw.Draw(img).rectangle([0, 0, img.width, 28], fill=(0, 0, 0))
    ImageDraw.Draw(img).text((8, 8), text, fill=(255, 255, 255))
    return img

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--output', default='demo_result.png')
    p.add_argument('--weights', default='experiments/pretrained_models/MambaIR_light4.pth')
    p.add_argument('--simulate', action='store_true',
                   help='trata a entrada como imagem em alta resolucao: reduz 4x e restaura')
    a = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(a.weights, device)
    img = Image.open(a.input).convert('RGB')

    if a.simulate:
        w, h = img.width // 4 * 4, img.height // 4 * 4
        hr = img.crop((0, 0, w, h))
        lr = hr.resize((w // 4, h // 4), Image.BICUBIC)
    else:
        hr, lr = None, img

    with torch.no_grad():
        t0 = time.time()
        sr = model(to_tensor(lr).to(device))
        if device == 'cuda':
            torch.cuda.synchronize()
        dt = time.time() - t0
    sr = to_image(sr)
    bic = lr.resize(sr.size, Image.BICUBIC)

    panels = [label(bic, 'Bicubic x4'), label(sr, 'MambaIR x4')]
    if hr is not None:
        panels.append(label(hr, 'Original (HR)'))
    canvas = Image.new('RGB', (sum(x.width for x in panels), panels[0].height))
    x = 0
    for pn in panels:
        canvas.paste(pn, (x, 0)); x += pn.width
    canvas.save(a.output)
    print(f'Entrada: {lr.size} -> Saida: {sr.size} | tempo: {dt:.2f}s | saida salva em {a.output}')
    if device == 'cuda':
        print(f'Memoria GPU maxima: {torch.cuda.max_memory_allocated() / 1e6:.0f} MB')