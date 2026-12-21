import sys
from PIL import Image, ImageDraw, ImageFont, ImageFilter
font = ImageFont.truetype(sys.argv[1], 34)
out = sys.argv[2]
for i, src in enumerate(sys.argv[3:], 1):
    im = Image.open(src).convert('RGB')
    W = 920; h = round(im.height * W / im.width)
    if h > 1080: W = round(W * 1080 / h); h = 1080
    im = im.resize((W, h), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    for x0, txt, bg, fg in [(0, 'ANTES', (36, 36, 36), (235, 235, 235)), (W // 2, 'DEPOIS', (134, 198, 240), (36, 36, 36))]:
        tw = d.textlength(txt, font=font); bx = x0 + (W // 2 - tw) / 2 - 22; by = h - 78
        d.rounded_rectangle([bx, by, bx + tw + 44, by + 54], 27, fill=bg)
        d.text((bx + 22, by + 8), txt, font=font, fill=fg)
    d.line([(W // 2, 0), (W // 2, h)], fill=(235, 235, 235), width=4)
    m = Image.new('L', (W, h), 0); ImageDraw.Draw(m).rounded_rectangle([0, 0, W - 1, h - 1], 32, fill=255)
    pad = 20; card = Image.new('RGBA', (W + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    sh = Image.new('RGBA', card.size, (0, 0, 0, 0)); sm = Image.new('L', card.size, 0)
    ImageDraw.Draw(sm).rounded_rectangle([pad, pad + 6, pad + W, pad + h + 6], 32, fill=150)
    sh.putalpha(sm.filter(ImageFilter.GaussianBlur(10))); card = Image.alpha_composite(card, sh)
    rgba = im.convert('RGBA'); rgba.putalpha(m); card.alpha_composite(rgba, (pad, pad))
    card.save(f'{out}/ba{i}.png'); print(i, card.size)
