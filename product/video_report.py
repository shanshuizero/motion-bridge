"""Render solve/edit preview tracks to two-view MP4 files and an offline HTML index."""
import argparse
from fractions import Fraction
from html import escape
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def sources(path):
    if (path / 'preview.json').is_file():
        yield path, '', '', ''
    elif (path / 'batch.json').is_file():
        for case in read(path / 'batch.json')['cases']:
            takes = case.get('takes', [])
            if case['state'] not in ('benchmark', 'verified') or not takes:
                yield None, case['source'], case['state'], case.get('reason', '')
                continue
            for take in takes:
                folder = (path / case['case'] / take['quality']).resolve().parent
                if not folder.is_relative_to(path):
                    raise ValueError('批次内的 take 路径越界')
                yield folder, case['source'], case['state'], ''
    else:
        raise ValueError('请选择包含 batch.json 的批次目录，或包含 preview.json 的 solve/edit 结果目录')


def render(folder, directory, stem, ffmpeg, ffprobe):
    from PIL import Image, ImageDraw
    meta = read(folder / 'preview.json')
    count = meta['frames']
    fps = Fraction(str(meta['fps']))
    clock = np.fromfile(folder / 'times.f64', dtype='<f8')
    if count < 2 or fps <= 0 or clock.shape != (count,) or not np.isfinite(clock).all():
        raise ValueError('无效的预览时钟')
    # Frame-indexed CFR video can only represent a uniformly sampled take.
    if not np.allclose(np.diff(clock), float(1/fps), rtol=1e-4, atol=1e-7):
        raise ValueError('采样时刻与帧率不符，不能按固定帧率输出此 take')
    tracks = []
    display_points = []
    profile = read(folder/'profile.json') if (folder/'profile.json').is_file() else {}
    for kind in ('source', 'v2'):
        topology = meta['views'][kind]
        parents = np.asarray(topology['parents'], dtype=int)
        positions = np.fromfile(folder / (kind+'.f32'), dtype='<f4').reshape(count, len(parents), 3)
        if (not np.isfinite(positions).all() or len(parents) != len(topology['names'])
                or np.any((parents < -1) | (parents >= len(parents)))):
            raise ValueError('无效的预览关节或父级')
        # A locked motion root can be metres behind the pelvis during locomotion.
        # It represents scene travel, and must not set the body framing or draw a tether.
        roots = ({meta['canonical_slots'].get('motion_root')} if kind=='v2' else
                 {n for n,slot in profile.get('mapping',{}).items() if slot=='motion_root'})
        visible = np.array([n not in roots for n in topology['names']])
        edges = [(p,j) for j,p in enumerate(parents) if p>=0 and visible[p] and visible[j]]
        if not edges:raise ValueError('找不到可绘制的身体骨段')
        tracks.append((positions,edges))
        display_points.append(positions[:,np.unique(edges)])

    pelvis = meta['views']['v2']['names'].index(meta['canonical_slots']['Hips'])
    center = tracks[1][0][:,pelvis,:]
    half_span = max(float(np.abs(pos[:,:,[0,2]]-center[:,None,[0,2]]).max()) for pos in display_points)
    ymin = min(0., *(float(pos[:,:,1].min()) for pos in display_points))
    ymax = max(float(pos[:,:,1].max()) for pos in display_points)
    scale = min(288/max(.1,half_span), 620/max(.1,ymax-ymin))
    bottom = 690 + ymin*scale
    movie = directory/(stem+'.mp4')
    poster = directory/(stem+'.png')
    command = [ffmpeg,'-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
               '-s','1280x720','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-crf','18',
               '-pix_fmt','yuv420p','-movflags','+faststart',str(movie)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder:
        try:
            for i in range(count):
                image = Image.new('RGB',(1280,720),'#17202b')
                draw = ImageDraw.Draw(image)
                for view,axis in enumerate((0,2)):
                    left = 640*view
                    origin = center[i,axis]
                    floor = round(bottom)
                    draw.line((left,floor,left+639,floor),fill='#8a9296')
                    step = .5
                    first = int(np.floor((origin-320/scale)/step))
                    last = int(np.ceil((origin+320/scale)/step))
                    # Cap the number of grid marks for highly unusual rig extents.
                    for grid in range(first,last+1,max(1,(last-first)//32)):
                        x = left+320+round((grid*step-origin)*scale)
                        if left<=x<left+640:draw.line((x,floor-4,x,floor+4),fill='#8a9296')
                    for (pos,edges),color,width in zip(tracks,('#ff786b','#59bdff'),(5,2)):
                        x = left+320+(pos[i,:,axis]-origin)*scale
                        y = bottom-pos[i,:,1]*scale
                        for a,b in edges:
                            draw.line((x[a],y[a],x[b],y[b]),fill=color,width=width)
                    draw.text((left+12,10),('FRONT' if not view else 'SIDE')+f'   {i+1}/{count}',fill='white')
                draw.line((640,0,640,719),fill='#71808a')
                if i==0:image.save(poster)
                encoder.stdin.write(image.tobytes())
        finally:
            encoder.stdin.close()
        if encoder.wait():raise RuntimeError('FFmpeg 编码失败')
    stream = json.loads(subprocess.check_output([ffprobe,'-v','error','-select_streams','v:0','-count_frames',
        '-show_entries','stream=nb_read_frames,avg_frame_rate,width,height,codec_name,pix_fmt','-of','json',str(movie)]))['streams'][0]
    if (int(stream['nb_read_frames'])!=count or Fraction(stream['avg_frame_rate'])!=fps or
            (stream['width'],stream['height'],stream['codec_name'],stream['pix_fmt'])!=(1280,720,'h264','yuv420p')):
        raise RuntimeError('编码后回读的帧数、帧率或格式不符')
    return meta, fps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path,help='batch.json 或 preview.json 所在目录')
    parser.add_argument('output',type=Path,help='新的报告目录')
    parser.add_argument('--ffmpeg',default='ffmpeg')
    parser.add_argument('--ffprobe',default='ffprobe')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():parser.error('输出目录已存在，请使用新目录')
    ffmpeg,ffprobe = shutil.which(args.ffmpeg),shutil.which(args.ffprobe)
    if not ffmpeg or not ffprobe:parser.error('需要 FFmpeg 与 ffprobe，可通过参数指定可执行文件')
    output.parent.mkdir(parents=True,exist_ok=True)
    cards=[]
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage=Path(tmp)/'report'
        stage.mkdir()
        for index,(folder,source,state,reason) in enumerate(sources(args.input.resolve()),1):
            if folder is None:
                cards.append('<article><h2>'+escape(source)+'</h2><p>'+escape(state+' '+reason)+'</p></article>')
                continue
            stem=f'take-{index:04d}'
            meta,fps=render(folder,stage,stem,ffmpeg,ffprobe)
            name=Path(meta['source']).name
            cards.append(f'<article><h2>{escape(name)} · {escape(meta["take"])}</h2>'
                f'<p>{meta["frames"]} 帧 · {fps} fps　{escape(state)}</p>'
                f'<video controls playsinline preload="none" poster="{stem}.png" src="{stem}.mp4"></video>'
                f'<p>源文件　{escape(source or meta["source"])}</p></article>')
        page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>重定向骨架视频对比</title><style>*{box-sizing:border-box}body{margin:2vw;background:#f1f4f5;color:#17232b;font:16px/1.5 system-ui,sans-serif}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,580px),1fr));gap:18px}article{background:white;padding:14px;border-radius:6px;min-width:0;overflow-wrap:anywhere}h2{font-size:18px}video{display:block;width:100%}b{color:#ae392f}strong{color:#196ea1}</style>
<h1>重定向骨架视频对比</h1><p><b>红色为对齐后的源骨架</b>，<strong>蓝色为统一骨架</strong>。左侧为正视图，右侧为侧视图。镜头水平跟随骨盆。视频采用求解器保存的预览轨迹。</p><main>'''
        (stage/'index.html').write_text(page+''.join(cards)+'</main></html>',encoding='utf8')
        stage.rename(output)
    print(output/'index.html')

if __name__=='__main__':main()
