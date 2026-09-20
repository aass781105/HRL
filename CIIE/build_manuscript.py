from pathlib import Path
import re, json, sys
from copy import deepcopy
from docx import Document
from docx.shared import Cm, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.enum.section import WD_SECTION_START
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent
EXPANDED = '--expanded' in sys.argv
STEM = 'CIIE2026_摘要與前三章_25篇文獻版' if EXPANDED else 'CIIE2026_摘要與前三章'
CHAPTERS = ROOT / ('chapters-25' if EXPANDED else 'chapters')
OUT = ROOT / (STEM+'.docx')
KEYS = ['An2023','Burke2013','Chang2022','Dietterich2000','Gao2006','Lei2024','Schulman2017','Song2022','Sutton1999','Vieira2003']
CITES = {k:str(i+1) for i,k in enumerate(KEYS)}
REFS = [
'An, Youjun, Chen, Xiaohui, Gao, Kaizhou, Li, Yinghe, and Zhang, Lin (2023). “Multiobjective Flexible Job-Shop Rescheduling With New Job Insertion and Machine Preventive Maintenance.” IEEE Transactions on Cybernetics, 53(5), 3101–3113. doi:10.1109/TCYB.2022.3151855.',
'Burke, Edmund K., Gendreau, Michel, Hyde, Matthew, Kendall, Graham, Ochoa, Gabriela, Özcan, Ender, and Qu, Rong (2013). “Hyper-heuristics: a survey of the state of the art.” Journal of the Operational Research Society, 64(12), 1695–1724. doi:10.1057/jors.2013.71.',
'Chang, Jingru, Yu, Dong, Hu, Yi, He, Wuwei, and Yu, Haoyu (2022). “Deep Reinforcement Learning for Dynamic Flexible Job Shop Scheduling with Random Job Arrival.” Processes, 10(4), 760. doi:10.3390/pr10040760.',
'Dietterich, Thomas G. (2000). “Hierarchical Reinforcement Learning with the MAXQ Value Function Decomposition.” Journal of Artificial Intelligence Research, 13, 227–303. doi:10.1613/jair.639.',
'Gao, Jie, Gen, Mitsuo, and Sun, Linyan (2006). “A Hybrid of Genetic Algorithm and Bottleneck Shifting for Flexible Job Shop Scheduling Problem.” Proceedings of the 8th Annual Conference on Genetic and Evolutionary Computation (GECCO ’06), 1157–1164. doi:10.1145/1143997.1144181.',
'Lei, Kun, Guo, Peng, Wang, Yi, Zhang, Jian, Meng, Xiangyin, and Qian, Linmao (2024). “Large-Scale Dynamic Scheduling for Flexible Job-Shop With Random Arrivals of New Jobs by Hierarchical Reinforcement Learning.” IEEE Transactions on Industrial Informatics, 20(1), 1007–1018. doi:10.1109/TII.2023.3272661.',
'Schulman, John, Wolski, Filip, Dhariwal, Prafulla, Radford, Alec, and Klimov, Oleg (2017). “Proximal Policy Optimization Algorithms.” arXiv:1707.06347v2. https://arxiv.org/abs/1707.06347.',
'Song, Wen, Chen, Xinyang, Li, Qiqiang, and Cao, Zhiguang (2023). “Flexible Job-Shop Scheduling via Graph Neural Network and Deep Reinforcement Learning.” IEEE Transactions on Industrial Informatics, 19(2), 1600–1610. doi:10.1109/TII.2022.3189725.',
'Sutton, Richard S., Precup, Doina, and Singh, Satinder (1999). “Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning.” Artificial Intelligence, 112(1–2), 181–211. doi:10.1016/S0004-3702(99)00052-1.',
'Vieira, Guilherme Ernani, Herrmann, Jeffrey W., and Lin, Edward (2003). “Rescheduling Manufacturing Systems: A Framework of Strategies, Policies, and Methods.” Journal of Scheduling, 6(1), 39–62. doi:10.1023/A:1022235519958.'
]
if EXPANDED:
    bib=json.loads((ROOT/'refs/bibliography-25.json').read_text(encoding='utf-8'))
    assert len(bib)==25
    KEYS=[r['key'] for r in bib]
    REFS=[r['reference'] for r in bib]
    CITES={k:str(i+1) for i,k in enumerate(KEYS)}

def citations(text):
    return re.sub(r'\[@(\w+)\]', lambda m:'['+CITES[m[1]]+']', text)

doc = Document(ROOT/'CIIE 2026_template_fullpaper_1.docx')
body = doc._element.body
for child in list(body):
    if child.tag != qn('w:sectPr'): body.remove(child)
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Cm(2.5)
sec.header_distance = sec.footer_distance = Cm(0)
for hf in [sec.header, sec.footer, sec.first_page_header, sec.first_page_footer, sec.even_page_header, sec.even_page_footer]:
    for child in list(hf._element): hf._element.remove(child)
sec.different_first_page_header_footer = False
for tag in ['w:docGrid','w:pgNumType']:
    el = sec._sectPr.find(qn(tag))
    if el is not None: sec._sectPr.remove(el)
cols=sec._sectPr.find(qn('w:cols')); cols.set(qn('w:num'),'1')

def fonts(run, size=10, bold=False):
    run.font.name='Times New Roman'; run.font.size=Pt(size); run.font.bold=bold
    rf=run._element.get_or_add_rPr().rFonts
    rf.set(qn('w:eastAsia'),'新細明體'); rf.set(qn('w:ascii'),'Times New Roman'); rf.set(qn('w:hAnsi'),'Times New Roman')

for name in ['Normal','Title','Heading 1','Heading 2','Heading 3','Caption']:
    if name not in doc.styles:
        doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    st=doc.styles[name]
    st.font.name='Times New Roman'; st.font.size=Pt(10); st.font.color.rgb=None
    st._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'新細明體')
    pf=st.paragraph_format
    pf.space_before=Pt(0); pf.space_after=Pt(0); pf.line_spacing=1
    pf.widow_control=True; pf.first_line_indent=Pt(0)
    for prop in ['w:pBdr','w:numPr','w:tabs']:
        ppr=st._element.find(qn('w:pPr'))
        if ppr is not None:
            el=ppr.find(qn(prop))
            if el is not None: ppr.remove(el)

def add_text(p, text, size=10, bold=False):
    text=citations(text)
    # Inline variables are rendered with actual subscript formatting.
    parts=re.split(r'([A-Za-zÀ-ÖØ-öø-ÿΑ-ω]+_[A-Za-z0-9]+|γ\^\(Δt/τ\))',text)
    for part in parts:
        if not part: continue
        if part=='γ^(Δt/τ)':
            p._p.append(put(el('oMath'),sup('γ','Δt/τ')))
        elif re.fullmatch(r'[A-Za-zÀ-ÖØ-öø-ÿΑ-ω]+_[A-Za-z0-9]+',part) and not part.startswith(('PPO_','GREEDY_')):
            a,b=part.split('_',1)
            r=p.add_run(a); fonts(r,size,bold)
            r=p.add_run(b); fonts(r,size,bold);r.font.subscript=True
        else:
            r=p.add_run(part); fonts(r,size,bold)

def para(text='', style=None, align=None, indent=True):
    p=doc.add_paragraph(style=style)
    p.alignment=align if align is not None else WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent=Pt(20) if indent else Pt(0)
    p.paragraph_format.space_after=Pt(3)
    p.paragraph_format.line_spacing=1
    add_text(p,text)
    return p

def heading(text, level=1):
    p=para(text, 'Heading '+str(level), WD_ALIGN_PARAGRAPH.CENTER if level==1 else WD_ALIGN_PARAGRAPH.LEFT,False)
    p.paragraph_format.space_before=Pt(8 if level==1 else 5)
    p.paragraph_format.space_after=Pt(4)
    p.paragraph_format.keep_with_next=True
    for r in p.runs: fonts(r,10,True)
    return p

# Editable Word equations: OMML structures, not raster images.
def el(tag, **attrs):
    n=OxmlElement('m:'+tag)
    for k,v in attrs.items():n.set(qn('m:'+k),str(v))
    return n
def mr(t):
    n=el('r'); rp=el('rPr'); sty=el('sty',val='p');rp.append(sty);n.append(rp)
    wr=OxmlElement('w:rPr');f=OxmlElement('w:rFonts');f.set(qn('w:ascii'),'Cambria Math');f.set(qn('w:hAnsi'),'Cambria Math');wr.append(f)
    sz=OxmlElement('w:sz');sz.set(qn('w:val'),'20');wr.append(sz);n.append(wr)
    tx=el('t');tx.set(qn('xml:space'),'preserve');tx.text=t;n.append(tx);return n
def put(parent, items):
    if not isinstance(items,(list,tuple)):items=[items]
    for x in items:parent.append(mr(x) if isinstance(x,str) else x)
    return parent
def sub(a,b):
    n=el('sSub');put(n,[put(el('e'),a),put(el('sub'),b)]);return n
def sup(a,b):
    n=el('sSup');put(n,[put(el('e'),a),put(el('sup'),b)]);return n
def hat(a):
    n=el('acc');pr=el('accPr');pr.append(el('chr',val='̂'));n.append(pr);n.append(put(el('e'),a));return n
def summ(b,term):
    n=el('nary');pr=el('naryPr');pr.append(el('chr',val='∑'));pr.append(el('limLoc',val='subSup'));pr.append(el('supHide',val='1'));n.append(pr)
    n.append(put(el('sub'),b));n.append(el('sup'));n.append(put(el('e'),term));return n
def eq_lines(lines,num):
    for ix,line in enumerate(lines):
        p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.LEFT
        pf=p.paragraph_format;pf.first_line_indent=Pt(0);pf.space_before=Pt(7 if ix==0 else 0);pf.space_after=Pt(7 if ix==len(lines)-1 else 0);pf.line_spacing=1
        pf.keep_with_next=ix<len(lines)-1
        pf.tab_stops.add_tab_stop(Cm(7.58),WD_TAB_ALIGNMENT.RIGHT)
        om=put(el('oMath'),line);p._p.append(om)
        if ix==len(lines)-1:
            r=p.add_run('\t('+str(num)+')');fonts(r)

def equation(n):
    if n==1: eq_lines([[sub('c','o'),'=',sub('s','o'),'+',sub('p','om'),',  ',sub('b','j'),'≥',sub('a','j'),','],[sub('s','o'),'≥max{t, ',sub('b','j'),', ',sub('c','pred(o)'),'}']],n)
    elif n==2:eq_lines([[sub('slack','j'),'(t)=',sub('d','j'),'−t−',sub('R','j'),'(t)']],n)
    elif n==3:
        a=sub(hat('A'),'k');rho=sub('ρ','k')
        eq_lines([[sup('L','clip'),'(θ)=',sub('E','k'),'[min{',deepcopy(rho),'(θ)',deepcopy(a),','],['    clip(',deepcopy(rho),'(θ),1−ε,1+ε)',deepcopy(a),'}]']],n)
    elif n==4:eq_lines([[sub('r','td,q'),'=−',sub('λ','td'),'(',sub('D','q'),'−',sub('D','q−1'),')/τ']],n)
    elif n==5:eq_lines([[sub('r','buf,k'),'=−',sub('λ','buf'),summ(['j∈',sup(sub('B','k'),'+')],['max{0,−',sub('slack','j'),'(',sub('t','k'),')}'] ),'/τ']],n)
    elif n==6:eq_lines([[sub('K','q'),'=0.001',sub('ASD','q'),'+0.1',sub('Flip','q'),'+',sub('MC','q'),','],[sub('r','stab,q'),'=−',sub('λ','stab'),sub('K','q')]],n)
    elif n==7:eq_lines([['OBJ=0.5MK+0.5TD'],['    +0.001',summ('q',sub('ASD','q')),'+0.1',summ('q',sub('Flip','q'))],['    +',summ('q',sub('MC','q'))]],n)

def table(lines):
    rows=[[c.strip() for c in l.strip().strip('|').split('|')] for l in lines if not re.match(r'^\|[\s:|\-]+\|$',l)]
    t=doc.add_table(rows=0,cols=len(rows[0]));t.autofit=False
    widths=[1.9,2.55,3.17] if len(rows[0])==3 else [1.95,2.1,1.55,2.02]
    pr=t._tbl.tblPr
    b=OxmlElement('w:tblBorders')
    for side in ['top','bottom','insideH']:
        item=OxmlElement('w:'+side);item.set(qn('w:val'),'single');item.set(qn('w:sz'),'4');item.set(qn('w:color'),'000000');b.append(item)
    pr.append(b)
    for i,row in enumerate(rows):
        cells=t.add_row().cells
        trpr=t.rows[-1]._tr.get_or_add_trPr();trpr.append(OxmlElement('w:cantSplit'))
        if i==0:trpr.append(OxmlElement('w:tblHeader'))
        for j,txt in enumerate(row):
            cells[j].width=Cm(widths[j]);p=cells[j].paragraphs[0];p.alignment=WD_ALIGN_PARAGRAPH.LEFT
            pf=p.paragraph_format;pf.line_spacing=1;pf.space_before=Pt(2);pf.space_after=Pt(2);pf.first_line_indent=Pt(0)
            if len(rows[0])==4: pf.keep_with_next=i<len(rows)-1
            # Human-readable Chinese mode names prevent long identifiers from breaking cells.
            txt=txt.replace('PPO_RESCHEDULE','完整重排').replace('PPO_APPEND','尾端追加').replace('GREEDY_INSERTION','受限插入')
            add_text(p,txt,10,i==0)
    for j,w in enumerate(widths):t.columns[j].width=Cm(w)
    doc.add_paragraph().paragraph_format.space_after=Pt(0)

eq_count=0
def markdown(text,skip_title=False):
    global eq_count
    lines=text.splitlines();i=0
    while i<len(lines):
        s=lines[i].strip();i+=1
        if not s:continue
        if s.startswith('|'):
            tbl=[s]
            while i<len(lines) and lines[i].strip().startswith('|'):tbl.append(lines[i].strip());i+=1
            if '下層策略' in tbl[0]:
                p=para('表2. 三種下層策略的修改範圍',align=WD_ALIGN_PARAGRAPH.CENTER,indent=False);p.paragraph_format.keep_with_next=True
            table(tbl);continue
        if s.startswith('$$'):
            eq_count+=1;equation(eq_count);continue
        if s.startswith('#'):
            s=s.lstrip('#').strip()
            if skip_title:skip_title=False;continue
            level=2 if re.match(r'\d+\.\d+',s) else 1
            p=heading(s,level)
            if s.startswith('Hierarchical Reinforcement Learning'):
                for r in p.runs: fonts(r,14,True)
                p=para('',align=WD_ALIGN_PARAGRAPH.CENTER,indent=False)
                fonts(p.add_run(''),12)
                p.paragraph_format.keep_with_next=True
            continue
        if s.startswith('表1.'):
            p=para(s,align=WD_ALIGN_PARAGRAPH.CENTER,indent=False);p.paragraph_format.keep_with_next=True
        else:para(s,indent=not s.startswith(('關鍵字','Keywords')))

abstract=(CHAPTERS/'00-abstract.md').read_text(encoding='utf-8')
title=abstract.splitlines()[0].lstrip('# ')
p=para(title,'Title',WD_ALIGN_PARAGRAPH.CENTER,False)
for r in p.runs:fonts(r,14,True)
p.paragraph_format.space_after=Pt(10)
# Reserve author/affiliation space without copying the reference paper's identities.
p=para('',align=WD_ALIGN_PARAGRAPH.CENTER,indent=False);p.paragraph_format.space_after=Pt(0)
fonts(p.add_run(''),12)
p=para('',align=WD_ALIGN_PARAGRAPH.CENTER,indent=False);p.paragraph_format.space_after=Pt(5)
fonts(p.add_run(''),12)
newsec=doc.add_section(WD_SECTION_START.CONTINUOUS)
cols=newsec._sectPr.find(qn('w:cols'));cols.set(qn('w:num'),'2');cols.set(qn('w:space'),'425');cols.set(qn('w:equalWidth'),'1')
markdown('\n'.join(abstract.splitlines()[1:]))
for f in ['01-introduction.md','02-literature.md','03-method.md']:
    markdown((CHAPTERS/f).read_text(encoding='utf-8'))
heading('參考文獻')
for i,r in enumerate(REFS):
    p=para(f'[{i+1}] {r}',indent=False)
    p.paragraph_format.left_indent=Pt(15);p.paragraph_format.first_line_indent=Pt(-15)
    p.paragraph_format.keep_together=True
markdown((CHAPTERS/'99-english-abstract.md').read_text(encoding='utf-8'))
doc.core_properties.author='';doc.core_properties.last_modified_by='';doc.core_properties.title=title
doc.core_properties.subject='CIIE 2026 摘要與前三章';doc.core_properties.comments=''
# Remove unused header/footer text retained in template relationship parts.
for part in doc.part.related_parts.values():
    if any(x in part.content_type for x in ['wordprocessingml.header','wordprocessingml.footer']):
        for child in list(part._element):part._element.remove(child)
doc.save(OUT)
merged='\n\n'.join((CHAPTERS/f).read_text(encoding='utf-8') for f in ['00-abstract.md','01-introduction.md','02-literature.md','03-method.md'])
merged+='\n\n## 參考文獻\n\n'+'\n\n'.join(f'[{i+1}] {r}' for i,r in enumerate(REFS))
merged+='\n\n'+(CHAPTERS/'99-english-abstract.md').read_text(encoding='utf-8')
(ROOT/(STEM+'.md')).write_text(citations(merged),encoding='utf-8')
assert eq_count==7
print(json.dumps({'docx':str(OUT),'bytes':OUT.stat().st_size,'equations':eq_count,'references':len(REFS)},ensure_ascii=False))
