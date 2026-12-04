"""Standalone diagnostic only. Removing this directory has no effect on the QA pipeline."""
from pathlib import Path
import cv2
from PIL import Image, ImageDraw

VIDEO=Path(__file__).resolve().parents[2]/'datasets/VideoMME/video/4V6G0qYVoBg.mp4'
def main():
    cap=cv2.VideoCapture(str(VIDEO))
    fps=cap.get(cv2.CAP_PROP_FPS)
    assert abs(fps-30)<.01
    cap.set(cv2.CAP_PROP_POS_FRAMES,2670)
    sheet=Image.new('RGB',(4*400,4*248))
    draw=ImageDraw.Draw(sheet)
    for delta in range(91):
        ok,bgr=cap.read()
        assert ok and abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-2671-delta)<.5
        if delta%6:continue
        i=delta//6
        image=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        image.thumbnail((400,224))
        x=i%4*400;y=i//4*248
        sheet.paste(image,(x,y))
        draw.text((x+4,y+224),f'{(2670+delta)/fps:.1f}s',fill='white')
    cap.release()
    out=Path(__file__).resolve().parent/'results'
    out.mkdir(exist_ok=True)
    sheet.save(out/'review.jpg',quality=90)
if __name__=='__main__':main()
