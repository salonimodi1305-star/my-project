"""
HR Resume Screening Dashboard — NLP + Python + Streamlit (v3)
Features: multiple JD/CV upload, NLP TF-IDF + cosine similarity, skill matching,
Top Applicant, ranking, GAP ANALYSIS, shortlist, CSV report, sample demo.
Run: streamlit run app.py
"""
import io, math, re, smtplib, ssl, zlib
from email.message import EmailMessage
from collections import Counter
import pandas as pd
import streamlit as st

try:
    from PyPDF2 import PdfReader
except ImportError:
    PdfReader = None
try:
    import docx
except ImportError:
    docx = None

STOPWORDS = {"the","and","for","with","are","you","your","will","have","has","this","that","from","our","who","can","all","any","per","etc","job","role","work","team","years","year","experience","required","skills","skill","ability","strong","good","knowledge","using","use","used","including","include","responsibilities","candidate"}
SKILL_BANK = ["python","sql","excel","power bi","tableau","dax","pivot table","vlookup","xlookup","power query","pandas","numpy","matplotlib","streamlit","machine learning","nlp","data analysis","data cleaning","data visualization","dashboard","mis reporting","kpi","statistics","mysql","sql server","postgresql","mongodb","aws","azure","git","communication","presentation","stakeholder management","business analysis","forecasting","a/b testing","etl","powerpoint","word"]
LEARN_TIPS = {"xlookup":"Excel mein XLOOKUP practice karo — VLOOKUP se aage ka step hai.","dax":"Power BI mein DAX measures banao: Total, Margin %, YoY %.","power bi":"Power BI dashboard project banao, slicers aur DAX ke saath.","sql":"SQL joins, GROUP BY aur window functions practice karo.","python":"Python pandas se data cleaning project karo.","tableau":"Tableau mein ek dashboard publish karo.","pivot table":"Excel PivotTable se summary reports banana seekho.","mis reporting":"Weekly MIS report format banana seekho.","kpi":"Business KPIs samjho: revenue, margin, conversion.","stakeholder management":"Presentation aur business communication practice karo."}

SAMPLE_JD = """Business Analyst - Ahmedabad. Strong Excel skills including Pivot Table, VLOOKUP and XLOOKUP.
Power BI dashboard development and DAX required. SQL for data analysis and MIS reporting.
KPI tracking, business analysis, stakeholder management, presentation and communication.
Python and data visualization advantage. Forecasting preferred."""
SAMPLE_CVS = {
 "Saloni Modi": "PGDM Data Science and Analytics. Skills: Excel, Pivot Table, VLOOKUP, Power BI, DAX, Tableau, SQL, Python, Pandas, data cleaning, data visualization, dashboard, MIS reporting, KPI, business analysis, presentation, communication. Data Analyst Intern: Excel and Power BI dashboards, KPI tracking.",
 "Priya Patel": "Business Analyst. Skills: Excel, Power BI, SQL, business analysis, stakeholder management, presentation, communication, KPI, dashboard, MIS reporting.",
 "Rahul Sharma": "Data Analyst. Skills: Python, SQL, Pandas, NumPy, Matplotlib, machine learning, statistics, data analysis, Excel.",
 "Amit Verma": "Sales Executive. Skills: communication, presentation, customer handling, field sales.",
}

def clean_text(t): return re.sub(r"\s+"," ",re.sub(r"[^a-z\s]"," ",t.lower())).strip()
def tokenise(t): return [x for x in clean_text(t).split() if x not in STOPWORDS and len(x)>2]
def extract_keywords(t,n=15): return [w for w,_ in Counter(tokenise(t)).most_common(n)]
def extract_skills(t):
    low=" "+clean_text(t)+" "
    return sorted({s for s in SKILL_BANK if s in low})

def tfidf_similarity(jd_text, cv_texts):
    docs=[tokenise(jd_text)]+[tokenise(c) for c in cv_texts]
    docs=[d+[" ".join(p) for p in zip(d,d[1:])] for d in docs]
    vocab=sorted({t for d in docs for t in d}); n=len(docs)
    idf={t:math.log((1+n)/(1+sum(1 for d in docs if t in d)))+1 for t in vocab}
    def vec(doc):
        c=Counter(doc); total=len(doc) or 1
        v={t:(c[t]/total)*idf[t] for t in c}
        norm=math.sqrt(sum(x*x for x in v.values())) or 1
        return {t:x/norm for t,x in v.items()}
    jv=vec(docs[0])
    return [round(sum(jv.get(t,0)*vec(d).get(t,0) for t in jv)*100,2) for d in docs[1:]]

def pdf_fallback_text(data: bytes) -> str:
    """Pure-Python PDF text extraction fallback (no library needed)."""
    texts=[]
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", data, re.S):
        chunk=m.group(1)
        try: chunk=zlib.decompress(chunk)
        except Exception: pass
        for s in re.findall(rb"\((?:\\.|[^\\)])*\)\s*Tj", chunk):
            inner=s[1:s.rfind(b")")]
            inner=inner.replace(rb"\(",b"(").replace(rb"\)",b")").replace(rb"\\",b"\\")
            texts.append(inner.decode("latin-1",errors="ignore"))
        for arr in re.findall(rb"\[(.*?)\]\s*TJ", chunk, re.S):
            parts=re.findall(rb"\((?:\\.|[^\\)])*\)", arr)
            texts.append("".join(p[1:-1].decode("latin-1",errors="ignore") for p in parts))
    return " ".join(texts)

def read_uploaded_file(uploaded) -> str:
    name=uploaded.name.lower(); data=uploaded.read()
    if name.endswith(".pdf"):
        if PdfReader is not None:
            try:
                text="\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
                if text.strip(): return text
            except Exception: pass
        return pdf_fallback_text(data) if len(data) < 5_000_000 else ""
    if name.endswith(".docx"):
        if docx is not None:
            try: return "\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs)
            except Exception: pass
        return ""
    return data.decode("utf-8",errors="ignore")

def extract_email(text):
    m=re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text or "")
    return m.group(0) if m else ""

def send_shortlist_mail(sender, password, smtp_host, smtp_port, to_email, candidate, jd_label, score, subject_t, body_t):
    msg=EmailMessage()
    msg["From"]=sender; msg["To"]=to_email
    msg["Subject"]=subject_t.format(candidate=candidate, jd=jd_label, score=score)
    msg.set_content(body_t.format(candidate=candidate, jd=jd_label, score=score))
    ctx=ssl.create_default_context()
    with smtplib.SMTP(smtp_host, smtp_port, timeout=30) as server:
        server.starttls(context=ctx)
        server.login(sender, password)
        server.send_message(msg)

def candidate_name(fn): return re.sub(r"[_-]+"," ",fn.rsplit(".",1)[0]).strip().title()

def run_screening(jd_text, cv_map):
    jd_skills=extract_skills(jd_text)
    names=list(cv_map.keys()); texts=[cv_map[n] for n in names]
    sims=tfidf_similarity(jd_text,texts); rows=[]
    for name,text,sim in zip(names,texts,sims):
        cv_skills=extract_skills(text)
        matched=sorted(set(jd_skills)&set(cv_skills)); missing=sorted(set(jd_skills)-set(cv_skills))
        skill_score=round(len(matched)/len(jd_skills)*100,2) if jd_skills else 0
        final=round(0.7*sim+0.3*skill_score,2)
        rows.append({"Candidate":name,"Final Score %":final,"NLP Similarity %":sim,"Skill Match %":skill_score,
                     "Matched Skills":", ".join(matched),"Missing Skills":", ".join(missing),
                     "Matched Count":len(matched),"Missing Count":len(missing),
                     "Email":extract_email(text),"Verdict":"Shortlist" if final>=45 else ("Interview ke liye soch sakte ho" if final>=30 else "Kam match")})
    return pd.DataFrame(rows).sort_values("Final Score %",ascending=False).reset_index(drop=True), jd_skills

# ---------------- UI ----------------
st.set_page_config(page_title="HR Resume Screening", layout="wide", page_icon="🧑‍💼")
st.markdown("""<style>
.stApp{background:linear-gradient(160deg,#f4f7ff,#fdf4ff)}
.hero{background:linear-gradient(90deg,#4f46e5,#9333ea,#db2777);color:white;padding:26px;border-radius:18px;margin-bottom:16px}
.hero h1{margin:0;font-size:32px}.hero p{margin:6px 0 0;opacity:.92}
.card{background:white;border-radius:16px;padding:18px;box-shadow:0 4px 18px rgba(80,60,180,.12);margin-bottom:12px}
.top{background:linear-gradient(120deg,#fff7e6,#ffe9f3);border:2px solid #f59e0b;border-radius:18px;padding:20px}
.chip{display:inline-block;padding:3px 10px;border-radius:999px;margin:2px;font-size:13px}
.ok{background:#dcfce7;color:#166534}.miss{background:#fee2e2;color:#991b1b}.kw{background:#e0e7ff;color:#3730a3}
</style>""",unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🧑‍💼 HR Resume Screening Dashboard</h1><p>JD daalo, CVs daalo — NLP batayega kaun sa CV sabse achha hai, gap analysis ke saath.</p></div>',unsafe_allow_html=True)

if "result" not in st.session_state: st.session_state.result=None
if "jd_skills" not in st.session_state: st.session_state.jd_skills=[]
if "jd_label" not in st.session_state: st.session_state.jd_label=""

tab1,tab2,tab3=st.tabs(["📤 Screening","🔍 Gap Analysis","ℹ️ Kaise Kaam Karta Hai"])
with tab1:
    c1,c2=st.columns(2)
    with c1:
        st.subheader("1️⃣ Job Description (JD)")
        jd_files=st.file_uploader("Multiple JD upload (PDF/DOCX/TXT)",type=["pdf","docx","txt"],accept_multiple_files=True,key="jd")
        jd_paste=st.text_area("Ya JD yahan paste karo",height=130)
    with c2:
        st.subheader("2️⃣ Candidate CVs")
        cv_files=st.file_uploader("Multiple CV upload (PDF/DOCX/TXT)",type=["pdf","docx","txt"],accept_multiple_files=True,key="cv")
        st.caption("Ranking ke liye kam se kam 2 CV daalo.")
    jds={}
    for f in jd_files or []:
        t=read_uploaded_file(f)
        if t.strip(): jds[candidate_name(f.name)]=t
        else: st.warning(f"⚠️ {f.name} ka text nahi padh paya — JD paste karke try karo.")
    if jd_paste.strip(): jds["Pasted JD"]=jd_paste
    jd_text=""; jd_label=""
    if jds:
        jd_label=st.selectbox("Kaunsi JD ke against screening?",list(jds.keys()))
        jd_text=jds[jd_label]
        st.markdown("**JD Keywords:** "+" ".join(f'<span class="chip kw">{k}</span>' for k in extract_keywords(jd_text)),unsafe_allow_html=True)
        sk=extract_skills(jd_text)
        st.markdown("**JD Skills:** "+(" ".join(f'<span class="chip ok">{s}</span>' for s in sk) if sk else "koi skill nahi mili"),unsafe_allow_html=True)
    a,b,c=st.columns(3)
    top_n=a.slider("Top kitne applicants?",1,20,5)
    cutoff=b.slider("Shortlist minimum score %",0,100,40)
    demo=c.button("▶️ Sample Demo Chalao",use_container_width=True)
    go=st.button("🚀 Screening Chalao",type="primary",use_container_width=True)
    if demo:
        res,sk=run_screening(SAMPLE_JD,SAMPLE_CVS)
        st.session_state.result=res; st.session_state.jd_skills=sk; st.session_state.jd_label="Sample Business Analyst JD"
    if go:
        if not jd_text.strip(): st.error("Pehle JD upload ya paste karo. PDF ka text na padhe to JD paste karo.")
        elif not cv_files: st.error("Pehle candidate CVs upload karo.")
        else:
            cv_map={}
            for f in cv_files:
                t=read_uploaded_file(f)
                if t.strip(): cv_map[candidate_name(f.name)]=t
                else: st.warning(f"⚠️ {f.name} ka text nahi padh paya, skip kiya.")
            if cv_map:
                res,sk=run_screening(jd_text,cv_map)
                st.session_state.result=res; st.session_state.jd_skills=sk; st.session_state.jd_label=jd_label
    res=st.session_state.result
    if res is not None and len(res):
        best=res.iloc[0]
        m1,m2,m3,m4=st.columns(4)
        m1.metric("Total Candidates",len(res)); m2.metric("Top Score",f"{best['Final Score %']}%")
        m3.metric("Shortlisted",int((res["Final Score %"]>=cutoff).sum())); m4.metric("JD Skills",len(st.session_state.jd_skills))
        st.markdown(f"""<div class="top"><h2>👑 Top Applicant: {best['Candidate']}</h2>
        <p><b>Score {best['Final Score %']}%</b> • Skill match {best['Skill Match %']}% • NLP similarity {best['NLP Similarity %']}%</p>
        <p>Matched: {best['Matched Skills'] or '—'}<br>Missing: {best['Missing Skills'] or 'kuch nahi, perfect match!'}</p></div>""",unsafe_allow_html=True)
        st.subheader(f"🏆 Top {min(top_n,len(res))} Applicants — {st.session_state.jd_label}")
        show=res.head(top_n).copy(); show.index=show.index+1; show.index.name="Rank"
        st.dataframe(show,use_container_width=True)
        st.bar_chart(res.head(top_n).set_index("Candidate")["Final Score %"])
        st.subheader("✅ Shortlisted Candidates")
        st.dataframe(res[res["Final Score %"]>=cutoff],use_container_width=True)
        st.download_button("⬇️ Ranking Report CSV",res.to_csv(index=False).encode(),file_name="applicant_ranking.csv",mime="text/csv")
        st.subheader("📧 Shortlisted Candidates Ko Mail Bhejo")
        shortlisted=res[res["Final Score %"]>=cutoff]
        with_mail=shortlisted[shortlisted["Email"]!=""]
        without_mail=shortlisted[shortlisted["Email"]==""]
        st.write(f"Shortlisted: {len(shortlisted)} • Email mila: {len(with_mail)} • Email nahi mila: {len(without_mail)}")
        if len(with_mail): st.dataframe(with_mail[["Candidate","Email","Final Score %"]],use_container_width=True)
        if len(without_mail): st.warning("In candidates ke CV mein email nahi mila: "+", ".join(without_mail["Candidate"]))
        with st.expander("✉️ Email Settings (HR ka email)"):
            sender=st.text_input("HR Email ID",placeholder="hr@company.com")
            app_password=st.text_input("Email App Password",type="password",help="Gmail ke liye normal password nahi, App Password lagega. Ye save nahi hota.")
            e1,e2=st.columns(2)
            smtp_host=e1.text_input("SMTP Server",value="smtp.gmail.com")
            smtp_port=e2.number_input("SMTP Port",value=587)
            subject_t=st.text_input("Mail Subject",value="Congratulations {candidate} - You are shortlisted for {jd}")
            body_t=st.text_area("Mail Message",height=150,value="Dear {candidate},\n\nCongratulations! Aapka CV {jd} role ke liye shortlist hua hai. Aapka match score {score}% hai.\n\nHamari HR team jald hi interview ke liye sampark karegi.\n\nBest regards,\nHR Team")
            confirm=st.checkbox("Main confirm karta/karti hoon ki shortlisted candidates ko mail bhejna hai")
            if st.button("📨 Shortlisted Ko Mail Bhejo",type="primary"):
                if not sender or not app_password: st.error("HR Email aur App Password daalo.")
                elif not confirm: st.error("Pehle confirm wala box tick karo.")
                elif not len(with_mail): st.error("Kisi shortlisted candidate ka email nahi mila.")
                else:
                    sent,failed=[],[]
                    for _,r in with_mail.iterrows():
                        try:
                            send_shortlist_mail(sender,app_password,smtp_host,int(smtp_port),r["Email"],r["Candidate"],st.session_state.jd_label,r["Final Score %"],subject_t,body_t)
                            sent.append(r["Candidate"])
                        except Exception as e:
                            failed.append(f"{r['Candidate']}: {e}")
                    if sent: st.success("✅ Mail bhej diya: "+", ".join(sent))
                    if failed: st.error("❌ Mail nahi gaya: "+" | ".join(failed))

with tab2:
    res=st.session_state.result
    if res is None or not len(res):
        st.info("Pehle Screening tab mein screening chalao ya Sample Demo dabao, phir yahan gap analysis dikhega.")
    else:
        st.subheader("🔍 Candidate vs JD — Gap Analysis")
        cand=st.selectbox("Candidate chuno",res["Candidate"].tolist())
        row=res[res["Candidate"]==cand].iloc[0]
        g1,g2,g3=st.columns(3)
        g1.metric("Final Score",f"{row['Final Score %']}%"); g2.metric("Skill Match",f"{row['Skill Match %']}%"); g3.metric("Verdict",row["Verdict"])
        matched=[s.strip() for s in row["Matched Skills"].split(",") if s.strip()]
        missing=[s.strip() for s in row["Missing Skills"].split(",") if s.strip()]
        st.markdown("**✅ Matched Skills:** "+" ".join(f'<span class="chip ok">{s}</span>' for s in matched),unsafe_allow_html=True)
        st.markdown("**❌ Missing Skills (Gap):** "+" ".join(f'<span class="chip miss">{s}</span>' for s in missing),unsafe_allow_html=True)
        if missing:
            st.subheader("📚 Gap Band Karne Ke Liye Seekho")
            for s in missing: st.write(f"- **{s}**: {LEARN_TIPS.get(s,'Is skill ka ek chhota project banao aur CV mein add karo.')}")
        st.subheader("📊 Saare Candidates Ka Skill Gap")
        gap=res[["Candidate","Matched Count","Missing Count"]].set_index("Candidate")
        st.bar_chart(gap)
        st.dataframe(res[["Candidate","Final Score %","Skill Match %","Matched Skills","Missing Skills","Verdict"]],use_container_width=True)

with tab3:
    st.markdown("""
### NLP Concepts
- **Text preprocessing**: lowercase, punctuation hatana
- **Tokenisation**: text ko shabdon mein todna
- **Stopword removal**: the, and, for jaise aam shabd hatana
- **TF-IDF**: JD aur CV ko numbers (vectors) mein badalna
- **Cosine similarity**: JD aur CV kitne milte-julte hain
- **Skill matching**: JD skills vs CV skills
- **Gap analysis**: kaunsi skills missing hain aur kya seekhna hai

### Score Formula
Final Score = 70% NLP similarity + 30% skill match. Score ranking ke liye hai, pass/fail nahi.
""")
