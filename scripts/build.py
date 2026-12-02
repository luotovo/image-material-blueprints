import argparse,csv,json,string,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,ImageDraw,ImageFont,ImageColor
from scipy.spatial.distance import cdist

def lab(rgb):
    s=np.asarray(rgb,dtype=float)/255
    s=np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4)
    xyz=s@np.array([[.4124564,.2126729,.0193339],[.3575761,.7151522,.1191920],[.1804375,.0721750,.9503041]])/[.95047,1,1.08883]
    f=np.where(xyz>(6/29)**3,np.cbrt(xyz),xyz/(3*(6/29)**2)+4/29)
    return np.stack([116*f[...,1]-16,500*(f[...,0]-f[...,1]),200*(f[...,1]-f[...,2])],axis=-1)

def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f: csv.writer(f).writerows(rows)

def default_palette(image,mode,k):
    if mode=='beads':
        q=image.quantize(colors=k,method=Image.Quantize.MEDIANCUT)
        colors=sorted(set(q.convert('RGB').getdata()))
        return [('Generic bead '+('#%02X%02X%02X'%rgb),rgb) for rgb in colors]
    # Approximate front-face sRGB swatches, not map colors or texture samples.
    dyes='white orange magenta light_blue yellow lime pink gray light_gray cyan purple blue brown green red black'.split()
    hexes='E9ECEC F07613 BD44B3 3AAFD9 F8C627 70B919 ED8DAC 3E4447 8E8E86 158991 792AAC 35399D 724728 546D1B A12722 141519'.split()
    return [('minecraft:'+d+'_wool',ImageColor.getrgb('#'+h)) for d,h in zip(dyes,hexes)] + [
        ('minecraft:'+n,ImageColor.getrgb('#'+h)) for n,h in [
            ('white_terracotta','D1B2A1'),('smooth_sandstone','E0D6AA'),
            ('mushroom_stem','D3C8BD'),('quartz_block','EBE5DE'),
            ('moss_block','596D2D'),('end_stone','DBDF9E'),('birch_planks','C0AF79')]]

def font(size):
    for name in ['DejaVuSans.ttf','arial.ttf']:
        try:return ImageFont.truetype(name,size)
        except OSError:pass
    return ImageFont.load_default()

def run(a):
    rgba=ImageOps.exif_transpose(Image.open(a.image)).convert('RGBA')
    image=Image.alpha_composite(Image.new('RGBA',rgba.size,a.background),rgba).convert('RGB')
    if a.crop:
        x,y,r,b=a.crop
        if not(0<=x<r<=image.width and 0<=y<b<=image.height):raise ValueError('crop outside image')
        image=image.crop(a.crop)
    w=a.width or min(96,image.width)
    h=max(1,round(w*image.height/image.width))
    if not(1<=w<=400 and h<=400 and 1<=a.colors<=26):raise ValueError('Use 1..400 cells per axis and 1..26 materials')
    small=image.resize((w,h),Image.Resampling.LANCZOS)
    if a.palette:
        rows=json.loads(Path(a.palette).read_text(encoding='utf-8-sig'))
        choices=[(v['name'],ImageColor.getrgb(v['hex'])) for v in rows]
    else:choices=default_palette(small,a.mode,a.colors)
    if not choices or len(set(n for n,c in choices))!=len(choices):raise ValueError('Palette needs unique material names')
    if a.mode=='minecraft' and any(not n.startswith('minecraft:') for n,c in choices):raise ValueError('Expected verified minecraft: block IDs')
    rgb=np.array([c for n,c in choices],dtype=np.uint8)
    pixels=lab(np.asarray(small).reshape(-1,3))
    distances=cdist(pixels,lab(rgb))
    # Greedily choose actual materials that most reduce total squared perceptual error.
    dist2=distances**2
    best=np.full(len(pixels),np.inf)
    selected=[]
    for _ in range(min(a.colors,len(choices))):
        score=np.minimum(best[:,None],dist2).sum(axis=0)
        j=int(score.argmin())
        if j in selected or score[j]>=best.sum():break
        selected.append(j);best=np.minimum(best,dist2[:,j])
    matrix=distances[:,selected].argmin(axis=1).reshape(h,w)
    used,matrix=np.unique(matrix,return_inverse=True)
    matrix=matrix.reshape(h,w)
    ids=[selected[i] for i in used]
    colors=rgb[ids]; names=[choices[j][0] for j in ids]
    codes=list(string.ascii_uppercase[:len(ids)])
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Choose an empty output folder')
    coded=np.array(codes)[matrix]
    write_csv(out/'matrix.csv',coded)
    counts=np.bincount(matrix.ravel())
    assert sum(counts)==w*h
    write_csv(out/'materials.csv',[['code','material','hex','quantity']]+[[s,n,'#%02X%02X%02X'%tuple(c),int(v)] for s,n,c,v in zip(codes,names,colors,counts)])
    px=Image.fromarray(colors[matrix]);px.save(out/'pixels.png')
    original=ImageOps.contain(image,(260,260))
    preview=ImageOps.contain(px,(260,260),Image.Resampling.NEAREST)
    cell=32; left=60;top=98;panel=left+w*cell+45
    sheet=Image.new('RGB',(panel+590,max(top+h*cell+42,460+32*len(ids))),'#FAF8F2')
    draw=ImageDraw.Draw(sheet); smallfont=font(13); letter=font(16); title=font(27)
    draw.text((24,18),f'{a.mode.upper()}   /   {w} x {h}   /   {w*h:,} pieces',font=title,fill='#222222')
    for y in range(h):
        draw.text((left-8,top+(y+.5)*cell),str(y+1),anchor='rm',fill='black',font=smallfont)
        for x in range(w):
            j=matrix[y,x];c=tuple(int(v) for v in colors[j]); ox=left+x*cell;oy=top+y*cell
            draw.rectangle((ox,oy,ox+cell-1,oy+cell-1),fill=c)
            draw.text((ox+cell/2,oy+cell/2),codes[j],anchor='mm',font=letter,fill='black' if lab(c)[0]>52 else 'white')
    for vertical,n in [(True,w),(False,h)]:
        for k in range(n+1):
            p=left+k*cell if vertical else top+k*cell
            line=(p,top,p,top+h*cell) if vertical else (left,p,left+w*cell,p)
            draw.line(line,fill='#603C32' if k%5==0 else '#9B948C',width=4 if k%10==0 else 2 if k%5==0 else 1)
            if vertical and k<n:draw.text((p+cell/2,top-8),str(k+1),anchor='ms',font=smallfont,fill='black')
    for i,(label,img) in enumerate([('Source',original),('Material preview',preview)]):
        ox=panel+i*285;draw.text((ox,75),label,font=letter,fill='black');sheet.paste(img,(ox,102))
    draw.text((panel,380),'KEY     MATERIAL / sRGB                             COUNT',font=letter,fill='black')
    for j,c in enumerate(colors):
        oy=415+32*j; col=tuple(int(v) for v in c)
        draw.rectangle((panel,oy,panel+24,oy+23),fill=col,outline='gray')
        draw.text((panel+33,oy),f'{codes[j]}    {names[j]}    #{col[0]:02X}{col[1]:02X}{col[2]:02X}',font=letter,fill='black')
        draw.text((panel+545,oy),str(counts[j]),anchor='ra',font=letter,fill='black')
    sheet.save(out/'blueprint.png',dpi=(300,300))
    if a.mode=='minecraft':
        write_csv(out/'layers.csv',[['y_above_base','x_from_left','length','code','block']]+list(runs(matrix[::-1],codes,names)))
    message=f'{w}列 × {h}行，共 {w*h} 格，{len(ids)} 种材料。每格一件，包含背景，不含备损。\n图纸、matrix.csv 均从左上角开始，行列从1起，向右向下读。每5格辅助线，每10格粗线。\n'
    message+=('正面朝向观察者，墙厚1格。layers.csv 从左下角起，x向画面右，y向上，偏移从0起，每段向右连续放置 length 个指定方块。HEX 为材质近似色，光照与资源包会改变显示。' if a.mode=='minecraft' else '按 materials.csv 对照字母逐行拼制。通用 HEX 是选购参考，非品牌色号；若需要精确采购，用指定品牌色卡重新匹配。')
    (out/'制作说明.txt').write_text(message,encoding='utf-8-sig')
    print(message)

def runs(rows,codes,names):
    for y,row in enumerate(rows):
        start=0
        for end in range(1,len(row)+1):
            if end==len(row) or row[start]!=row[end]:
                j=row[start];yield [y,start,end-start,codes[j],names[j]];start=end

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('image');p.add_argument('mode',choices=['beads','minecraft']);p.add_argument('out')
    p.add_argument('--width',type=int);p.add_argument('--colors',type=int,default=13);p.add_argument('--palette');p.add_argument('--crop',type=int,nargs=4);p.add_argument('--background',default='white')
    run(p.parse_args())

