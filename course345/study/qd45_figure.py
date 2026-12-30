"""Draw the same four course examples using the stored augmentation coordinates."""
from pathlib import Path
import zipfile,json
from PIL import Image, ImageDraw, ImageFont
import os
ROOT=Path(__file__).resolve().parents[1]/"outputs"
OUT=ROOT/"top1_qd45"
FONTS=Path(os.getenv("WINDIR","C:/Windows"))/"Fonts"
def render():
    with zipfile.ZipFile(ROOT/"qd45.zip") as f:
        examples=json.loads(f.read("examples.json"))
    scale=2
    image=Image.new("RGB",(1540*scale,1170*scale),"#F7F8FB")
    draw=ImageDraw.Draw(image)
    ink="#172640"
    def txt(x,y,value,size=21,color=ink,bold=False,anchor="lm"):
        font=ImageFont.truetype(str(FONTS/("msyhbd.ttc" if bold else "msyh.ttc")),size*scale)
        draw.text((x*scale,y*scale),value,font=font,fill=color,anchor=anchor)
    txt(50,53,"同一张画，四种训练增强",36,bold=True)
    txt(51,106,"灰线标出原图位置。每个示例都展示扰动已触发的情况，省略各组共有的随机旋转。",20,"#53647C")
    cols=[("orig","原图","训练集样本",ink),("smooth","平滑扰动","同一笔内缓慢偏移","#10756A"),
          ("slip","局部抖动","单笔内最多 8 个点","#B75128"),("combo","组合扰动","平滑和抖动同时触发","#634AB7"),
          ("style","宽高与倾斜","全图共用一次变换","#1665AA")]
    for col,(_,label,sub,color) in enumerate(cols):
        cx=252+col*276
        txt(cx,167,label,25,color,True,"mm")
        txt(cx,208,sub,18,"#53647C",anchor="mm")
    for row,(k,label) in enumerate([("29","自行车"),("32","生日蛋糕"),("64","猫"),("134","吉他")]):
        d=examples[k]
        item=d["orig"]
        x,y=zip(*item)
        midx,midy=(max(x)+min(x))/2,(max(y)+min(y))/2
        unit=171/max(max(x)-min(x),max(y)-min(y),1)
        cy=352+row*214
        txt(63,cy,label,20,ink,True,"mm")
        for col,(key,_,_,color) in enumerate(cols):
            cx=252+col*276
            draw.rounded_rectangle(((cx-132)*scale,(cy-101)*scale,(cx+132)*scale,(cy+101)*scale),
                                   radius=13*scale,fill="white",outline="#DFE4EB",width=2)
            def strokes(data,paint,width):
                i=0
                for length in d["sizes"]:
                    pts=[((cx+(u-midx)*unit)*scale,(cy+(v-midy)*unit)*scale) for u,v in data[i:i+length]]
                    draw.line(pts,fill=paint,width=width,joint="curve")
                    for u,v in [pts[0],pts[-1]]:
                        r=width/2
                        draw.ellipse((u-r,v-r,u+r,v+r),fill=paint)
                    i+=length
            if col:
                strokes(item,"#D5DBE6",6)
            strokes(d[key],color,4 if col else 5)
    txt(51,1135,"CS182   /   Quick, Draw! 345      ·      训练增强示例      ·      仅用于说明变换方式",18,"#53647C")
    image.resize((1540,1170),Image.Resampling.LANCZOS).save(OUT/"augment.png")
if __name__=="__main__":
    render()
