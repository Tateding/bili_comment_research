# -*- coding: utf-8 -*-
"""Full-population (non-sampled) rule-based classification of bilibili comments
into viewpoint categories, with likes/reply stats and correctness scoring.
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_comments, resolve_io  # noqa: E402

INPUT_PATH, OUTDIR, DATASET = resolve_io("Full-population rule-based comment classification")

df = load_comments(INPUT_PATH)
df = df.rename(columns={
    "评论内容": "text", "点赞数": "likes", "回复数": "replies",
    "用户名": "user", "IP属地": "ip",
})
df["text"] = df["text"].astype(str)


def strip_emo(s):
    return re.sub(r"\[[^\[\]]{1,10}\]", "", s)


df["clean"] = df["text"].apply(strip_emo)
df["clean_len"] = df["clean"].str.replace(r"\s+", "", regex=True).str.len()

AT_BOT = re.compile(r"@(MilkyAi|AI[全总视频课代表小助理]{0,6}|Ai[好记]{0,3}|总结猫|豆包|deepseek)", re.I)
GREETING_ONLY = re.compile(
    r"^(感谢|谢谢|支持|顶|已投币|三连|收藏了|mark|标记|学习了|受教了|好的|好|棒|牛|牛啊|牛逼|"
    r"厉害|加油|关注了|订阅了|真的很好|太有意思了)[!！。～~\s\d]*$"
)

# priority-ordered rules -> category code
CAT_ORDER = ["irrelevant", "reject_invest", "emotional_neg", "motive_skeptic",
             "method_critique", "aggressive_alt", "endorse", "question",
             "personal_story", "other"]

RE_REJECT = re.compile(r"不如存银行|不如存钱|远离投资|别投了|不建议投资|普通人.{0,4}远离|不建议以定投|不推荐以定投|股票不建议")
RE_EMOTION_NEG = re.compile(
    r"骗子|画饼|割韭菜|收割|智商税|洗脑|忽悠|坑人|恰饭|恰烂钱|诈骗|一定是骗|百分百是骗"
)
RE_MOTIVE = re.compile(
    r"流量.{0,6}(赚|钱|收入)|恰流量|视频.{0,4}(赚钱|变现)|无非是多一份|悖论|一家之言|"
    r"没有财富自由的人教|卖铲子|自己不做.{0,6}教别人|讲课的都是自己没赚到钱"
)
RE_METHOD = re.compile(
    r"2015|区间|只算到|为什么不算|数据.{0,3}错|市盈率|pe|PE|百分位|择时|太理想|太乐观|"
    r"不现实|夸张|微笑曲线|回撤|负和博弈|滑坡谬误|幸存者|选择性|cherry|限购|限额|"
    r"浮亏|崩盘|牛熊|止盈|高买低卖|指数编织|正规市场|大A.{0,10}(不行|亏钱|难)|"
    r"无脑定投.{0,10}(亏|吃大亏|挣不到|不可能)|纳指.{0,10}(赚钱|上行)|链条断|情绪波动不可控|"
    r"3-5年浮亏|拿不住|保证50%|一年10%|人类低风险极限|巴菲特.{0,10}(50%|大资金|小资金)|"
    r"结构性问题|理想化|不切实际"
)
RE_AGGRESSIVE = re.compile(
    r"个股|杠杆|梭哈|抄底|满仓|借钱炒股|借钱投|加仓|热门股|白酒|新能源|科创板|全仓|"
    r"做空|择时.{0,3}(赚|优于)|主动.{0,3}(选股|买股)|30%回报|风口"
)
RE_ENDORSE = re.compile(
    r"认同|受益|感谢分享|受教了|坚持定投|长期持有.{0,6}(赚|涨|盈)|定投.{0,6}(赚|盈利|收益|涨)|"
    r"大道至简|功德无量|说得很好|说得对|讲得很好|干货|专业|以亲身经历|背书|赢在起跑线|"
    r"翻两倍|翻了.{0,2}倍|身家.{0,4}翻|越滚越快|数学.{0,4}是有效的|定投的成立背后是数学"
)
RE_QUESTION = re.compile(r"(请问|求教|怎么买|如何买|求推荐|在哪买|求大佬|怎么开户|哪个平台|求解答|求解惑)")
RE_PERSONAL = re.compile(
    r"我.{0,6}(定投|投资|炒股|买了|亏了|赚了|攒了|存了)|工作.{0,3}年|.{0,3}岁.{0,10}(工作|投资|存款)|"
    r"^\d+年.{0,10}(开始|定投|入市)|\d+w滚到|滚到\d+"
)


def classify(row):
    t = row["text"]
    clean_len = row["clean_len"]

    if clean_len <= 1 or AT_BOT.search(t) or GREETING_ONLY.match(row["clean"].strip()):
        return "irrelevant"
    if RE_REJECT.search(t):
        return "reject_invest"
    if RE_EMOTION_NEG.search(t) and len(t) < 80:
        return "emotional_neg"
    if RE_MOTIVE.search(t):
        return "motive_skeptic"
    if RE_METHOD.search(t):
        return "method_critique"
    if RE_AGGRESSIVE.search(t):
        return "aggressive_alt"
    if RE_ENDORSE.search(t):
        return "endorse"
    if RE_QUESTION.search(t) and ("?" in t or "？" in t):
        return "question"
    if RE_PERSONAL.search(t):
        return "personal_story"
    return "other"


df["cat"] = df.apply(classify, axis=1)

LABELS = {
    "irrelevant": "无关/无实质(表情包/求总结/纯附和)",
    "reject_invest": "主张不投资/持有现金更好",
    "emotional_neg": "情绪化否定(骗子/画饼/无具体论证)",
    "motive_skeptic": "质疑创作者动机(流量/悖论/一家之言)",
    "method_critique": "方法论质疑(区间选取/PE择时/10%假设等)",
    "aggressive_alt": "主张更激进方案(个股/杠杆/择时优于定投)",
    "endorse": "认同/背书/经验佐证核心方案",
    "question": "求助提问(不构成观点)",
    "personal_story": "个人经历分享(中性,无法判定对错)",
    "other": "其他/未分类",
}

CORRECTNESS = {
    "irrelevant": None,
    "reject_invest": 15,
    "emotional_neg": 10,
    "motive_skeptic": 45,
    "method_critique": 80,
    "aggressive_alt": 25,
    "endorse": 70,
    "question": None,
    "personal_story": None,
    "other": None,
}

summary = df.groupby("cat").agg(
    count=("text", "size"),
    avg_likes=("likes", "mean"),
    avg_replies=("replies", "mean"),
    total_likes=("likes", "sum"),
).reset_index()
summary["pct"] = (summary["count"] / len(df) * 100).round(1)
summary["avg_likes"] = summary["avg_likes"].round(2)
summary["avg_replies"] = summary["avg_replies"].round(2)
summary["label"] = summary["cat"].map(LABELS)
summary["correctness"] = summary["cat"].map(CORRECTNESS)
summary = summary.sort_values("count", ascending=False)

print("=== FULL POPULATION CLASSIFICATION (n=%d) ===" % len(df))
print(summary[["cat", "label", "count", "pct", "avg_likes", "avg_replies", "correctness"]].to_string(index=False))

print("\n=== TOP EXAMPLES PER CATEGORY (by likes) ===")
for cat in CAT_ORDER:
    sub = df[df["cat"] == cat].sort_values("likes", ascending=False)
    if len(sub) == 0:
        continue
    print(f"\n--- {LABELS[cat]} (n={len(sub)}) ---")
    for _, r in sub.head(4).iterrows():
        txt = r["text"].replace("\n", " ")
        if len(txt) > 140:
            txt = txt[:140] + "..."
        print(f"  [likes={r['likes']} replies={r['replies']}] {txt}")

out_path = OUTDIR / "output_classified.csv"
df.to_csv(out_path, index=False, encoding="utf-8-sig")
print(f"\nSaved: {out_path}")
