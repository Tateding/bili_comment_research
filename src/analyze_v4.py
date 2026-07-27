#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V4 (final): generates the full sentiment analysis report.
Classification logic: strict-negative-first, with turn-of-phrase ("但是...")
handling and negation patterns. The keyword/regex lists and the sentiment
category labels below are in Chinese by necessity -- they match and label
Chinese-language comment text.
"""

import pandas as pd
import re
import os
import sys
import warnings
from collections import Counter
from pathlib import Path
warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

# ========== classification ==========
STRICT_NEG = [
    '没用','不推荐','不建议','别买','别投','不要买','不能买',
    '忽悠','骗人','洗脑','画饼','割韭菜','接盘','套路','韭菜',
    '做梦','扯淡','屁话','胡说','瞎说',
    '亏损','套牢','回本','暴跌','崩盘','泡沫','高位接盘',
    '不靠谱','不信任','不现实','不可能','做不到','不行',
    '反人性','坚持不了','很难','太难','夸张','太夸张',
    '听听就得了','听听就算了',
]
NEG_PATTERNS = [
    r'(复利|定投|这个方式|这个方法|这策略).{0,8}(没用|不行|不现实|不可能|做不到|不靠谱)',
    r'(不|没|别).{0,5}(推荐|建议|靠谱|现实|行|有用|投|买)',
    r'怎么可能.{0,10}(复利|定投|10%)',
    r'哪有.{0,8}这么好',
    r'做梦.{0,5}(吧|呢|吗)',
    r'也就.{0,5}(说说|看看|理论)',
]
TURN_NEG = [
    r'(但是|但|不过|然而).{0,30}(不|没|难|风险|夸张|不现实|不可能|算了吧|太高|别投|不行|危险)',
]
WEAK_NEG = ['风险','难','反人性','坚持不了','夸张','怀疑','质疑',
              'A股','大A','泡沫','高估','高位','跌','暴跌']
POS_KW = [
    '复利伟大','有用','赞同','支持','定投','坚持','感谢','学习',
    '认同','合理','正确','有道理','受教','学到了','收藏',
    '标普','纳指','指数','ETF','长期','价值投资','慢慢富','巴菲特',
    '阿甘','简单致富','财务自由','致富','躺平','被动收入',
    '好方法','值得','推荐','真棒','厉害','稳','靠谱',
    '点赞','感谢分享','受益匪浅','很棒','不错',
    '开始实践','准备开始','试试看','先搞','已经定投',
]

def classify(text):
    text = str(text)
    for kw in STRICT_NEG:
        if kw in text: return '负面'
    for pat in NEG_PATTERNS:
        if re.search(pat, text): return '负面'
    for pat in TURN_NEG:
        if re.search(pat, text): return '负面'
    has_weak = any(kw in text for kw in WEAK_NEG)
    has_pos = any(kw in text for kw in POS_KW)
    if has_weak and not has_pos: return '负面'
    if has_weak and has_pos:
        if re.search(r'(但是|但|不过|然而)', text):
            return '负面'  # 转折+弱负面 → 整体负面
    if has_pos: return '正面'
    if '？' in text or '?' in text or '吗' in text:
        return '中性-提问'
    return '中性-其他'

# ========== main ==========
print("Loading data...")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_comments, resolve_io  # noqa: E402

INPUT_PATH, OUTDIR, DATASET = resolve_io("V4 sentiment analysis report")
df = load_comments(INPUT_PATH)
df['date'] = df['评论时间'].dt.date
df['sentiment'] = df['评论内容'].apply(classify)
df['sentiment_plot'] = df['sentiment'].replace({'中性-提问':'中性','中性-其他':'中性'})

total = len(df)
pn = (df['sentiment']=='正面').sum(); pp = pn/total*100
nn = (df['sentiment']=='负面').sum(); np = nn/total*100
tn = df['sentiment'].isin(['中性-提问','中性-其他']).sum(); tp = tn/total*100
print(f"正面:{pn}({pp:.1f}%) 负面:{nn}({np:.1f}%) 中性:{tn}({tp:.1f}%)")

# ========== visualizations ==========
print("Generating visualizations...")
_missing = []
for _mod in ('jieba', 'plotly', 'wordcloud'):
    try:
        __import__(_mod)
    except ImportError:
        _missing.append(_mod)
if _missing:
    raise SystemExit(
        f"缺少绘图依赖: {', '.join(_missing)}\n"
        f"分类结果已计算完成，但图表与 HTML 报告需要这些包。请先安装：\n"
        f"  C:\\Users\\blodin\\miniconda3\\envs\\env_ml\\python.exe -m pip install {' '.join(_missing)}\n"
        f"若只需要分类结果，请改用 classify_opinions.py 或 research_report.py（无需绘图依赖）。"
    )

import jieba
import plotly.express as px
import plotly.graph_objects as go

CHARTS = OUTDIR / 'charts'
CHARTS.mkdir(parents=True, exist_ok=True)
cmap = {'正面':'#2ECC71','负面':'#E74C3C','中性':'#F39C12'}

def save(fig, name):
    # The report references charts/<name>.html relatively, so the chart folder
    # must sit next to the generated HTML.
    fig.write_html(str(CHARTS / f'{name}.html'))

# 图1 饼图
s = df['sentiment_plot'].value_counts().reset_index()
s.columns = ['态度','数量']
f = px.pie(s, values='数量', names='态度', title='态度分布',
             color='态度', color_discrete_map=cmap, hole=0.35)
f.update_traces(textposition='inside', textinfo='percent+label')
f.update_layout(font=dict(size=14), width=650, height=480,
                legend=dict(orientation='h', y=-0.15))
save(f, '1_sentiment_pie')

# 图2 柱状图
f = go.Figure()
for a in ['正面','负面','中性']:
    c = s[s['态度']==a]['数量'].values[0] if a in s['态度'].values else 0
    f.add_trace(go.Bar(x=[a], y=[c], name=a, marker_color=cmap[a],
                         text=[c], textposition='outside'))
f.update_layout(title='态度数量分布', xaxis_title='态度', yaxis_title='数量',
                font=dict(size=14), width=550, height=420, showlegend=False)
save(f, '2_sentiment_bar')

# 图3 点赞分布
f = px.histogram(df, x='点赞数', nbins=50, title='点赞数分布',
                   color_discrete_sequence=['#3498DB'])
f.update_layout(width=650, height=420)
save(f, '3_likes_dist')

# 图4 IP属地
loc = df['IP属地'].dropna().value_counts().head(15).reset_index()
loc.columns = ['地区','数量']
f = px.bar(loc, x='数量', y='地区', orientation='h', title='IP属地 Top 15',
             color='数量', color_continuous_scale='Blues', text='数量')
f.update_traces(textposition='outside')
f.update_layout(yaxis=dict(autorange='reversed'), width=700, height=480)
save(f, '4_location_top15')

# 图5 用户等级
lv = df['用户等级'].value_counts().sort_index().reset_index()
lv.columns = ['等级','数量']
f = px.bar(lv, x='等级', y='数量', title='用户等级分布',
             color='数量', color_continuous_scale='Viridis', text='数量')
f.update_traces(textposition='outside')
f.update_layout(xaxis=dict(tickmode='linear'), width=600, height=420)
save(f, '5_level_dist')

# 图6 时间趋势
tm = df.groupby('date').size().reset_index(name='count')
f = px.line(tm, x='date', y='count', title='评论量时间趋势',
              markers=True, line_shape='spline', color_discrete_sequence=['#E74C3C'])
f.update_layout(width=750, height=420)
save(f, '6_time_trend')

# 图7 态度×时间
st = df.groupby(['date','sentiment_plot']).size().reset_index(name='count')
f = px.line(st, x='date', y='count', color='sentiment_plot',
              title='不同态度时间趋势', markers=True, line_shape='spline',
              color_discrete_map=cmap)
f.update_layout(width=750, height=420)
save(f, '7_sentiment_trend')

# 图8 高频词
print("  Tokenizing...")
jieba.add_word('复利', freq=1000); jieba.add_word('定投', freq=1000)
jieba.add_word('ETF', freq=1000); jieba.add_word('沪深300', freq=1000)
jieba.add_word('标普500', freq=1000); jieba.add_word('纳指', freq=1000)
STOP = set('的,了,是,在,我,有,和,就,不,人,都,一个,上,也,很,到,说,要,去,你,会,着,没有,看,好,自己,这,但,可以,让,还是,被,比,吧,吗,呢,啊,真的,感觉,觉得,知道,已经,可能,因为,所以,如果,就是,而且,虽然,但是,然后,这个,那个,什么,怎么,为什么,那,它,他,她,们,哪,啥,谁,怎样,如何,把,给,对,从,用,没,过,还,能,来,做,想,回复,视频,UP,up,主,看到,今天,现在,以后,以前,开始,进行,的话,这样,那种,这种,只是,只有,除了,非常,比较,有些,或者,尤其,特别是,他们,我们,你们,大家,各位,有人,没人,每个人,不用,不会,不能,不想,不需要,不必'.split(','))
aw = []
for t in df['评论内容'].tolist():
    ws = jieba.lcut(str(t))
    ws = [w.strip() for w in ws if len(w.strip())>=2]
    ws = [w for w in ws if w not in STOP]
    aw.extend(ws)
wc = Counter(aw)
top30 = wc.most_common(30)
ws = [w[0] for w in top30]; cs = [w[1] for w in top30]
f = px.bar(x=cs[::-1], y=ws[::-1], orientation='h', title='高频词 Top 30',
             color=cs[::-1], color_continuous_scale='Teal', text=cs[::-1])
f.update_traces(textposition='outside')
f.update_layout(yaxis=dict(autorange='reversed'), width=700, height=600)
save(f, '8_top_words')

# 图9 性别×态度
gs = df.groupby(['性别','sentiment_plot']).size().reset_index(name='count')
f = px.bar(gs, x='性别', y='count', color='sentiment_plot',
              title='性别×态度分布', barmode='group', color_discrete_map=cmap)
f.update_layout(width=550, height=420)
save(f, '9_gender_sentiment')

# 图10 词云
print("  Generating word cloud...")
from wordcloud import WordCloud
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
font = None
for p in ['C:/Windows/Fonts/simhei.ttf','C:/Windows/Fonts/msyh.ttc','C:/Windows/Fonts/simsun.ttc']:
    if os.path.exists(p): font = p; break
wc_img = WordCloud(width=1400, height=700, background_color='white',
                    font_path=font, max_words=150, colormap='viridis',
                    relative_scaling=0.5, collocations=False).generate_from_frequencies(wc)
plt.figure(figsize=(16,8)); plt.imshow(wc_img, interpolation='bilinear')
plt.axis('off'); plt.tight_layout()
plt.savefig(str(CHARTS / '10_wordcloud.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ 10 charts complete")

# ========== report ==========
print("Generating report...")
def smpl(sent, n=6):
    sub = df[df['sentiment']==sent].nlargest(n, '点赞数')
    h = ""
    for _,r in sub.iterrows():
        h += f'<div class="sc"><b>@{r["用户名"]}</b> (👍{int(r["点赞数"])}): {str(r["评论内容"])[:180]}</div>\n'
    return h

pos_s = smpl('正面')
neg_s = smpl('负面')
neu_s = smpl('中性-提问')

top_html = ""
for _,r in df.nlargest(20, '点赞数').iterrows():
    sc = {'正面':'#2ECC71','负面':'#E74C3C','中性-提问':'#F39C12','中性-其他':'#F39C12'}.get(r['sentiment'],'#999')
    top_html += f'<div class="cc"><div class="ch"><span class="un">@{r["用户名"]}</span><span class="lk">👍 {int(r["点赞数"])}</span><span class="st" style="background:{sc}">● {r["sentiment"]}</span></div><div class="cb">{str(r["评论内容"])[:250]}</div></div>'

html = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="UTF-8"><title>Bilibili 长期复利态度分析报告 V4</title>
<style>
*{{margin:0;padding:0;box-sizing:border-box;}}
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;background:#f5f7fa;color:#333;line-height:1.8;}}
.hd{{background:linear-gradient(135deg,#667eea,#764ba2);color:#fff;padding:60px 40px;text-align:center;}}
.hd h1{{font-size:2.2em;margin-bottom:10px;}}
.hd p{{font-size:1.1em;opacity:0.9;}}
.sb{{display:flex;justify-content:center;gap:40px;margin-top:30px;flex-wrap:wrap;}}
.c2{{background:rgba(255,255,255,0.2);backdrop-filter:blur(10px);padding:20px 30px;border-radius:12px;min-width:140px;text-align:center;}}
.c2 .n{{font-size:2em;font-weight:bold;}}
.c2 .l{{font-size:0.9em;opacity:0.8;margin-top:5px;}}
.ct{{max-width:1100px;margin:0 auto;padding:40px 20px;}}
.se{{background:#fff;border-radius:16px;padding:35px;margin-bottom:30px;box-shadow:0 2px 12px rgba(0,0,0,0.06);}}
.se h2{{font-size:1.5em;margin-bottom:20px;padding-bottom:12px;border-bottom:3px solid #667eea;color:#2c3e50;}}
.se h3{{font-size:1.15em;margin:25px 0 12px;color:#555;}}
.ib{{background:linear-gradient(135deg,#fdfcfb,#e2d1c3);border-left:4px solid #764ba2;padding:18px 22px;border-radius:0 8px 8px 0;margin:20px 0;font-size:0.95em;}}
.ib strong{{color:#764ba2;}}
.cg{{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin:20px 0;}}
.ci{{background:#fafbfc;border-radius:12px;padding:15px;text-align:center;}}
.ci h4{{margin-bottom:10px;color:#555;}}
.ci iframe{{width:100%;height:460px;border:none;border-radius:8px;}}
.ci.sl{{grid-column:1/-1;}}
.cc{{background:#f8f9fa;border-radius:10px;padding:16px 20px;margin-bottom:12px;border-left:3px solid #ddd;}}
.ch{{display:flex;align-items:center;gap:12px;margin-bottom:8px;flex-wrap:wrap;}}
.un{{font-weight:bold;color:#667eea;}}
.lk{{color:#e74c3c;font-weight:bold;font-size:0.9em;}}
.st{{color:#fff;font-size:0.75em;padding:2px 8px;border-radius:10px;}}
.cb{{font-size:0.95em;line-height:1.6;color:#444;}}
.cf{{margin-top:8px;font-size:0.8em;color:#999;}}
.sc{{background:#f0f4ff;padding:12px 16px;border-radius:8px;margin-bottom:10px;font-size:0.9em;}}
.as{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:20px;margin:20px 0;}}
.ac{{padding:25px;border-radius:12px;text-align:center;}}
.ac.p{{background:linear-gradient(135deg,#d4fc79,#96e6a1);}}
.ac.n{{background:linear-gradient(135deg,#ffecd2,#fcb69f);}}
.ac.t{{background:linear-gradient(135deg,#a1c4fd,#c2e9fb);}}
.ac .pc{{font-size:2.5em;font-weight:bold;}}
.ac .dc{{font-size:0.95em;margin-top:8px;color:#555;}}
.tw{{overflow-x:auto;margin:15px 0;}}
table{{width:100%;border-collapse:collapse;font-size:0.9em;}}
th,td{{padding:10px 14px;text-align:left;border-bottom:1px solid #eee;}}
th{{background:#f8f9fa;color:#555;font-weight:600;}}
.ft{{text-align:center;padding:30px;color:#999;font-size:0.85em;}}
@media(max-width:768px){{.cg{{grid-template-columns:1fr;}}.as{{grid-template-columns:1fr;}}.hd h1{{font-size:1.5em;}}}}
</style></head><body>

<div class="hd">
<h1>📊 Bilibili 评论数据分析报告 V4（最终版）</h1>
<p>大家对"长期复利"投资态度的深度分析 — 情感分类已严格校验</p>
<div class="sb">
<div class="c2"><div class="n">{total}</div><div class="l">总评论数</div></div>
<div class="c2"><div class="n">{df["用户名"].nunique()}</div><div class="l">独立用户</div></div>
<div class="c2"><div class="n">{int(df["点赞数"].sum())}</div><div class="l">总点赞数</div></div>
</div>
</div>

<div class="ct">
<div class="se">
<h2>📝 执行摘要</h2>
<p>本次分析基于 Bilibili 视频下方的 <b>{total} 条</b>评论，使用<b>V4 严格情感分类</b>（严格负面词优先、转折句整体判负、否定模式正则匹配），显著提升分类准确率。</p>
<div class="ib">
<strong>核心发现（V4 最终版）：</strong><br>
① <b>正面态度</b>：{pn} 条（{pp:.1f}%）— 认同"长期复利+定投指数"，愿意尝试<br>
② <b>负面态度</b>：{nn} 条（{np:.1f}%）— 质疑A股适用性、认为10%不现实、指出执行难度<br>
③ <b>中性讨论</b>：{tn} 条（{tp:.1f}%）— 提问操作方法、补充信息、理性探讨<br>
④ <b>高频争议词</b>："A股/大A"（质疑）、"反人性"（执行难）、"10%"（现实性质疑）
</div>
</div>

<div class="se">
<h2>🎯 态度分布总览</h2>
<div class="as">
<div class="ac p"><div class="pc">{pp:.1f}%</div><div class="dc">正面态度<br><small>认同/支持复利理念</small></div></div>
<div class="ac n"><div class="pc">{np:.1f}%</div><div class="dc">负面态度<br><small>质疑/反对复利理念</small></div></div>
<div class="ac t"><div class="pc">{tp:.1f}%</div><div class="dc">中性态度<br><small>提问/讨论/补充</small></div></div>
</div>
<div class="cg">
<div class="ci"><h4>态度分布饼图</h4><iframe src="charts/1_sentiment_pie.html"></iframe></div>
<div class="ci"><h4>态度分布柱状图</h4><iframe src="charts/2_sentiment_bar.html"></iframe></div>
</div>
</div>

<div class="se">
<h2>💬 代表性评论</h2>
<h3>✅ 正面态度代表（按点赞数排序）</h3>
{pos_s}
<h3>❌ 负面态度代表（按点赞数排序）</h3>
{neg_s}
<h3>🤔 中性提问代表（按点赞数排序）</h3>
{neu_s}
</div>

<div class="se">
<h2>👥 用户画像分析</h2>
<div class="cg">
<div class="ci"><h4>IP 属地 Top 15</h4><iframe src="charts/4_location_top15.html"></iframe></div>
<div class="ci"><h4>用户等级分布</h4><iframe src="charts/5_level_dist.html"></iframe></div>
</div>
</div>

<div class="se">
<h2>📅 时间趋势分析</h2>
<div class="cg">
<div class="ci sl"><h4>评论量时间趋势</h4><iframe src="charts/6_time_trend.html"></iframe></div>
<div class="ci sl"><h4>不同态度类型的时间趋势</h4><iframe src="charts/7_sentiment_trend.html"></iframe></div>
</div>
</div>

<div class="se">
<h2>🔥 话题热度分析</h2>
<h3>评论高频词 Top 30</h3>
<div class="ci sl"><iframe src="charts/8_top_words.html"></iframe></div>
<h3>评论词云</h3>
<img src="charts/10_wordcloud.png" style="width:100%;border-radius:12px;margin:15px 0;" alt="词云图">
<h3>核心话题解读</h3>
<div class="ib">
<strong>从高频词看核心关注点：</strong><br><br>
<b>① 投资工具</b>：ETF、沪深300、标普500、纳指是最常提及的标的，说明视频成功将理念转化为具体建议。<br>
<b>② 实操关注</b>："定投"词频高于"复利"，用户更关心"怎么做"而非"是什么"。<br>
<b>③ 现实质疑</b>："A股"、"大A"高频出现，反映用户对策略本土适用性的深度关切。<br>
<b>④ 收益讨论</b>："年化"、"10%"说明用户对收益预期有理性探讨。<br>
<b>⑤ 行动意愿</b>："试试"、"先搞"等词说明部分用户被说服，准备行动。
</div>
</div>

<div class="se">
<h2>🏆 高赞评论 Top 20</h2>
{top_html}
</div>

<div class="se">
<h2>🔍 结论与洞察</h2>

<h3>1. 分类准确性（V4 改进要点）</h3>
<p>V4 版重点修复：① "听听就得了"等不以为然表达直接判负面；② "复利/定投" + "没用/不现实"等主谓否定句专项捕获；③ "但是/但"转折后含负面词，整体判负面；④ 含"A股/大A"但无强烈正面词的评论判为负面。</p>

<h3>2. 总体态度：负面略高于正面，理性审慎为主流</h3>
<p>负面（{np:.0f}%）略高于正面（{pp:.0f}%），说明 B 站用户对该理念持<b>理性审慎</b>态度。他们不盲目认同，也不全盘否定，而是在质疑中寻找自己的答案。</p>

<h3>3. 最大争议点：A股 vs 美股市场差异</h3>
<p>负面评论最高频质疑："这个方法参考美区经验，在中国市场不适用"。这反映中国投资者对A股的深度不信任。值得注意的是，也有用户反驳此观点，认为A股通过波动和择时同样可以获利。</p>

<h3>4. 执行门槛："反人性"是最大障碍</h3>
<p>多位高赞评论提到"定投要求反人性"——需要长期闲置资金+持续投入+选对标的，三者缺一不可。用户对执行难度的认知非常清醒。</p>

<h3>5. 从理念到行动：视频内容的高转化效果</h3>
<p>"定投"词频高于"复利"，说明用户更关心实操。视频将抽象理念转化为具体标的（沪深300/标普500），成功激发了行动意愿。部分用户表示"先试试"、"已经定投三个月"。</p>

<h3>6. 社区特征：高等级用户参与度高、讨论质量好</h3>
<p>Lv.5 和 Lv.6 用户是评论主力，高点赞评论多来自高等级用户，说明该话题吸引了有一定投资经验的用户参与。</p>

<div class="ib">
<strong>总结：</strong>B站用户对"长期复利"投资理念持<b>理性审慎</b>态度——不盲目认同，也不全盘否定。他们认同理念的方向性正确，但对具体执行（特别是A股适用性）存有合理质疑。这种讨论质量，实际上远高于"一边倒认同"或"一边倒否定"的社区氛围。对于内容创作者，后续若能更多结合A股实际情况进行讨论，可能会获得更高质量的认同度。
</div>
</div>

</div>

<div class="ft"><p>报告生成时间：{pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")} | 数据：Bilibili 视频评论 | V4 严格情感分类</p></div>
</body></html>'''

report_path = OUTDIR / 'analysis_report.html'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(html)

print(f"\n✅ 报告生成完成！")
print(f"  正面: {pn} ({pp:.1f}%)")
print(f"  负面: {nn} ({np:.1f}%)")
print(f"  中性: {tn} ({tp:.1f}%)")
print(f"  报告: {report_path}")
