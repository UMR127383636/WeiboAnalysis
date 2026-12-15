from pathlib import Path
import os
if not os.environ.get("EMOPULSE_ANALYSIS_ROOT"):
    raise SystemExit("Use python rebuild_timeline_bert.py for current BERT analysis.")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parents[1]
font = None
for candidate in ("C:/Windows/Fonts/msyh.ttc","C:/Windows/Fonts/simhei.ttf",
                  "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
    if Path(candidate).exists():
        font=candidate
        break
if font is None:
    raise RuntimeError("请安装微软雅黑、黑体或 Noto Sans CJK SC 中文字体后重跑 rebuild_timeline_bert.py")
font_manager.fontManager.addfont(font)
plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
names=pd.read_csv(root/'topic/topic_name.csv').set_index('topic_id').topic_name
t=pd.read_csv(root/'topic/topic_emotion_table.csv').set_index('topic_id')
labels=['angry','fear','happy','neutral','sad','surprise']
fig,ax=plt.subplots(figsize=(9,max(6,len(t)*.43)))
m=ax.imshow(t[labels],aspect='auto',vmin=0,vmax=1,cmap='Blues')
ax.set_xticks(range(6),['愤怒','恐惧','积极','无情绪','悲伤','惊奇'])
ax.set_yticks(range(len(t)),names.loc[t.index])
for i,row in enumerate(t[labels].values):
    for j,value in enumerate(row):
        ax.text(j,i,f'{value:.0%}',ha='center',va='center',color='white' if value>.52 else '#122132')
ax.set_title('各话题中模型预测的情绪占比')
fig.tight_layout()
fig.savefig(root/'figures/fig_topic_emotion_heatmap.png',dpi=180)
plt.close(fig)
s=t.n_posts.sort_values()
fig,ax=plt.subplots(figsize=(9,max(5,len(t)*.38)))
ax.barh(names.loc[s.index],s/s.sum()*100,color='#397779')
ax.set_xlabel('占已分配话题微博的比例（%）')
fig.tight_layout()
fig.savefig(root/'figures/fig_topic_share.png',dpi=180)
plt.close(fig)
kw=pd.read_csv(root/'topic/topic_keywords.csv')
for j,g in kw[kw.topic_id.isin(t.index)].groupby('topic_id'):
    img=Image.new('RGB',(1200,640),'white')
    draw=ImageDraw.Draw(img)
    occupied=[]
    rng=np.random.default_rng(42+j)
    for item in g.itertuples():
        size=int(28+65*(item.weight/g.weight.max()))
        face=ImageFont.truetype(font,size)
        x0,y0,x1,y1=draw.textbbox((0,0),item.keyword,font=face)
        for attempt in range(5000):
            x=int(rng.integers(12,1180-x1)); y=int(rng.integers(10,620-y1))
            box=(x+x0-4,y+y0-4,x+x1+4,y+y1+4)
            if all(box[2]<a or box[0]>c or box[3]<b or box[1]>e for a,b,c,e in occupied):
                draw.text((x,y),item.keyword,font=face,fill=['#24526b','#247269','#613e57'][item.rank%3])
                occupied.append(box)
                break
    img.save(root/f'figures/fig_wordcloud_topic{j:02}.png',dpi=(180,180))
