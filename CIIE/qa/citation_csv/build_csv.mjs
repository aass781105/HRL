import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import assert from 'node:assert/strict';
import {Workbook} from '@oai/artifact-tool';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '../..');
const source = JSON.parse(await fs.readFile(path.join(here, 'citation_sources.json'), 'utf8'));

// Research classification and synthesis, checked against local papers and reading records.
// Fields: category, method, problem, use in CIIE, original evidence, boundaries.
const analysis = {
  An2023: [
    '動態FJSP；新工單插入；預防維護；重排程；穩定性；多目標；演化演算法',
    '建立不完全預防維護（IPM）模型，結合具自適應參考向量的NSGA-III/ARV、混合種群初始化及關鍵路徑局部搜尋，聯合最佳化排程與維護。',
    '新工單插入與機台預防維護下的彈性零工重排程。五項目標為最大完工時間、總工作負荷、最大負荷偏差、排程不穩定度及生產成本。',
    '2.3：引用其換機、改序及開始時間變動的分類，以及同時變動時採较高偏離等級的量測方式，作為本文區分時間與結構擾動的文獻依據。',
    '本地原刊PDF第1頁摘要；第3頁Sec.II.C重排策略；第5頁Sec.II.E式(10)–(14)，尤以式(13)不穩定度；Sec.III方法。',
    '含預防維護；其階層式偏離分數不等於本文ASD、Flip、MC的逐次加權和。其插入策略與本文允許舊工序右移的受限插入不能直接等同。'
  ],
  Aytug2005: [
    '綜述；製造不確定性；動態排程；重排觸發；穩定性；資源協調',
    '文獻綜述與概念整理，分析排程在生產執行、資源協調、重排頻率與變動成本中的作用。',
    '不確定性使預定排程失效時，如何協調排程與現場執行，以及權衡反應速度、生產績效與重配置成本。不是提出單一FJSP求解器。',
    '1.1：排程還用於人員、工具與上下游協調，不能只看完工績效。2.2：頻繁更新可能損害協調用途，觸發頻率須衡量計算需求與安排連續性。',
    'Sec.2.2（原刊pp.89–91）；Sec.4.3.1（pp.96–97）重排頻率；Sec.4.3.4（pp.100–101）績效與變動代價；Sec.6.1–6.3（pp.105–106）。',
    '屬綜述背景，不代表所有FJSP都具有相同效益；未將其轉述的研究視為本文直接實驗證據。正式卷期年為2005。'
  ],
  Burke2013: [
    '綜述；超啟發式；高層方法選擇；階層決策；方法定位',
    '整理超啟發式的選擇型／生成型、建構式／擾動式、線上／離線學習等分類，並區分啟發式選擇與解接受機制。',
    '如何在既有啟發式或其組件的空間中搜尋、選擇或生成解題方法，以提高方法可重用性。不限於排程或動態FJSP。',
    '2.5：選擇型超啟發式對應本文高層在既定模式間選擇、下層產生排程的分工，用於界定研究為強化學習驅動的階層化排程策略選擇。',
    '作者稿Sec.3／PDF p.3分類；Sec.4.2／pp.7–9選擇與接受，尤其4.2.1強化學習選擇；Sec.7／pp.20–22討論。',
    '概念依據，並未驗證本文四動作Gate；選擇既有模式不等於生成新啟發式，也不保證跨領域泛用性。'
  ],
  Chang2022: [
    '動態FJSP；隨機新工單到達；DRL；DDQN；複合派工規則；交期',
    '以雙重深度Q網路（DDQN）從四種複合派工規則中選擇，於工單到達及工序完成等事件進行派工決策。',
    '隨機工單到達下的動態FJSP，透過機台指派與工序排序控制早完工及遲交懲罰。',
    '2.2：作為事件觸發、DDQN選擇複合派工規則與交期目標的例子。2.4：與直接工序／機台配對方法對照，說明規則選擇是另一種動態反應粒度。',
    '出版社PDF pp.1–4問題與事件；Sec.3.4–3.7動作、獎勵與DDQN；Sec.4–6實驗與結論。',
    '早完工與遲交懲罰不等於本文總遲交TD；未提供本文四模式修改限制或ASD／Flip／MC穩定性模型。'
  ],
  Dietterich2000: [
    '強化學習理論；HRL；MAXQ；子任務分解；價值函數分解',
    '以MAXQ子任務圖分解複雜MDP，將動作價值拆成子任務價值與完成函數，研究MAXQ學習、狀態抽象與遞迴最適性條件。',
    '一般序列決策中的長期任務學習、子任務重用與抽象。不是動態FJSP求解方法。',
    '2.5：提供子任務與價值函數分解的階層概念，同時明確指出本文不實作MAXQ，亦不移用其收斂條件至神經網路PPO。',
    'Sec.3.2–3.3／PDF pp.12–16；Sec.4.1／pp.21–24最適性；Sec.4.2定理3／p.27；Sec.5.1–5.2／pp.34–48狀態抽象。',
    '高層Gate搭配下層PPO不自動等於MAXQ；原文的條件式理論結果不能當作本文PPO的收斂或全域最優保證。'
  ],
  Fuladi2024: [
    '動態FJSP；新工單到達；機台故障；重排程；混合後設啟發式',
    '混合遺傳演算法（GA）、模擬退火（SA）及變動鄰域搜尋（VNS）；新工單事件下保留已開始工序，對未開始工序及新增工序重排。',
    '處理新工單與機台故障等動態事件下的FJSP，以最小化最大完工時間為目標。',
    '2.2：用作非學習重排方法的代表，引用其GA／SA／VNS組成及新工單重排邊界；與Shen及Yao的效率與穩定性多目標方法比較。',
    'Sec.3式(1)／PDF pp.3、5；Sec.4／pp.5、7–8混合方法；Sec.5.2／pp.8–11新工單處理；Sec.7／p.18結論。',
    '未包含本文總遲交及排程穩定性目標。既有閱讀紀錄指出故障篩選不等號及SA接受說明有不一致，未將其當作本文實作規則。'
  ],
  Gao2006: [
    '靜態FJSP；機台指派；工序排序；混合遺傳演算法；瓶頸搜尋；多目標',
    '以機台指派與工序序列的雙向量編碼，結合遺傳演算法及瓶頸移動局部搜尋；透過關鍵路徑上的換序與換機鄰域改善解。',
    '靜態FJSP的機台指派與工序排序聯合求解。考慮最大完工時間、最大機台工作負荷及總工作負荷，正規化後加權評估。',
    '1.1、2.1：說明FJSP同時涉及指派與排序，以及兩者透過負載與關鍵路徑相互影響，作為本文區分模式可修改變數的基礎。',
    'GECCO 2006原文Sec.2–3問題與表示；Sec.4，尤以4.3適應值；Sec.5瓶頸搜尋；Sec.7結論。',
    '為2006年GECCO會議論文，不是2007年期刊篇。未建立動態到達或穩定性模型，也未採用其三個目標必然不衝突的敘述。'
  ],
  Lei2024: [
    '動態FJSP；隨機新工單到達；大規模排程；HRL；工單釋放控制；DDQN；GNN',
    '高層DDQN決定是否釋放暫存工單，將動態問題分成靜態子問題；下層以GNN選工序、MLP選機台，以多指針網路（MPN）表示策略並透過multi-PPO訓練。',
    '新工單加工資訊事前未知的大規模DFJSP，聯合控制子問題形成時機、工序排序與機台指派；下層以最小化子問題最大完工時間為目標。',
    '1.2：釋放時機與階層分工已有研究先例。2.5及表1：作為最接近本文的二元釋放架構，對照本文增加釋放後的完整重排／追加／插入模式選擇。',
    '本地原刊PDF第1頁摘要；第3頁貢獻；Sec.III／原刊pp.1010–1013：高層釋放、下層工序與機台代理；PDF第6頁下層makespan獎勵。',
    '控制是否釋放不等於控制三種舊排程修改權限；未提供本文逐次ASD、Flip、MC的穩定性模型。正式卷期年2024。'
  ],
  Oh2022: [
    'FJSP；隨機加工時間；順序相依換線；回報分布強化學習（Distributional RL）；多代理；非隨機新工單到達',
    '將參數共享的獨立機台學習者與隱含分位數網路（IQN）結合，使用局部觀察及离散事件模擬，以閒置和換線時間產生局部回饋。',
    '所有工單在回合開始即到達、但加工與換線時間具有高變異性的FJSP；以改善最大完工時間為目標。',
    '2.4：說明多代理分工、IQN與局部回饋設計，並區分時間隨機性與新工單隨機到達；內文明確不將此文當作隨機釋放的證據。',
    'Sec.2問題定義；Sec.3.1–3.2參數共享與IQN；Sec.4.1.3式(15)–(19)獎勵；Sec.5離散事件設定；Sec.8結論。',
    '不是HOLD／release方法；未考慮本文TD與排程穩定性。不要將摘要提及的故障等一般變異例子視為其已實作的隨機到達事件。'
  ],
  Ouelhadj2009: [
    '綜述；動態排程；資源事件；工單事件；反應式與預測反應式排程',
    '系統整理動態事件、排程策略及求解方法，涵蓋啟發式、後設啟發式、多代理與人工智慧技術，討論局部修復與完整重建。',
    '靜態排程遇到現場不可預期擾動後失效，如何分類事件、規劃／反應策略及動態更新方法。',
    '1.1：引用工單／資源事件，以及完全反應式、預測反應式、穩健主動式排程分類。2.2：支撐比較動態排程時先界定是否保有原計畫及觸發事件。',
    'Sec.1–3／原刊pp.417–420；Sec.4.1排程修復；Sec.6結論。',
    '綜述的分類不等於局部修復必然優於完整重排；正式卷期年2009，線上發表年2008。'
  ],
  Park2021: [
    '靜態JSP；GNN；PPO；直接工序派工；有效決策時點；稠密回饋',
    '以關係別圖聚合整合前序、後序及共享機台鄰居資訊，配合PPO actor-critic選擇可行工序；略過無選擇空間的轉移，累積中間獎勵。',
    '固定加工機台的標準JSP，學習可用機台上的工序派工政策，以最大完工時間改善為導向；回饋使用負等待工件數。',
    '2.4第1段：引用圖關係表示及略過平凡轉移，並與FJSP配對動作區分。第2段：引用等待工件數稠密回饋，說明訓練訊號須與最終完工目標區分。',
    '作者稿Sec.3.1–4.1／PDF pp.4–7；Sec.3.2–3.3有效決策點；Sec.4.2、5.2–5.3／pp.8–9：PPO與等待回饋。',
    '不包含可替代機台及隨機插單；負等待工件數不等於makespan；其半MDP決策事件不同於本文工單釋放事件。'
  ],
  Pujawan2004: [
    '實務個案；排程不穩定性；穩定性量測；開始時間／設計／數量變動',
    '以印尼鞋廠現場觀察與十個規劃週期資料進行個案研究，建立結合變動類型、類型權重及受影響訂單量的不穩定度模型，權重採AHP判斷。',
    '量化製造現場排程反覆變更的程度與來源，辨識開始時間、設計規格及數量變動。不是FJSP最佳化演算法。',
    '1.1：穩定性代價與現場承諾相關，單一總量不足以描述各種變動。2.3：量尺須依決策層級定義，該文的時間／設計／數量分類不能直接視為本文ASD／Flip／MC。',
    'Sec.3.1–3.5／原刊pp.517–522；Sec.3.4式(1)–(2)／pp.519–520量測與權重；Sec.4／pp.522–523結語。',
    '單一鞋業個案，不是FJSP實驗；開始時間、設計、數量與本文時間、順序、機台的分類不同，其AHP權重不可直接移植。'
  ],
  Ren2024: [
    '動態FJSP；插單；機台故障；加工時間變動；AGV；MachineRank；D3QN；規則選擇',
    '以MachineRank綜合機台使用狀態與跨機工序轉移關係，建立七種複合派工規則，再以D3QN選擇規則；獎勵結合MachineRank與預測／實際遲交率變化。',
    '包含新工單、故障、加工時間變化及AGV搬運狀態的動態FJSP，以規則選擇回應擾動及交期壓力。',
    '2.2：作為MachineRank＋D3QN處理多種動態事件與搬運狀態的例子，界定其與本文僅到達事件之差異。2.4：作為複合派工規則選擇的動態學習方法。',
    'PDF pp.3–5 MachineRank；pp.6–7動態事件；pp.9–11動作與獎勵；pp.13–14故障案例；p.15結論。',
    '未將learning stability視為排程穩定性，未見本文逐次ASD／Flip／MC。以明確動態小節為準，避免基本假設與後續插單敘述間的落差。'
  ],
  Schulman2017: [
    '強化學習演算法；PPO；策略梯度；裁剪替代目標；方法基礎',
    '提出PPO，以新舊策略的動作機率比構成裁剪替代目標，配合actor-critic與多輪小批次更新提高策略梯度的資料使用效率。',
    '一般強化學習中策略更新幅度與樣本效率的折衷。不是排程問題或排程穩定性模型。',
    '2.4：說明PPO裁剪目標限制過大更新的誘因，但不自動保證排程可行。3.3：提供Gate及兩個學習型下層採用的PPO裁剪目標公式。',
    'arXiv:1707.06347v2，Sec.3式(7)裁剪目標；Sec.5實作及actor-critic。',
    '裁剪不是硬性的信賴域或單調改善保證；排程可行性由環境、遮罩與輸出檢查維持。本篇依CIIE引用版本列為arXiv預印本。'
  ],
  ShenYao2015: [
    '動態FJSP；新工單與故障；事件觸發；重排程；穩定性；多目標演化',
    '建立動態FJSP數學模型，以ε-MOEA等多目標演化方法求解；用事件修復、歷史排程與啟發式規則初始化種群，再依偏好選擇執行解。',
    '動態FJSP同時考慮最大完工時間、加權遲交、最大機台負荷與穩定性；透過關鍵事件及资源閒置／工單累積門檻決定介入。',
    '1.2：效率與穩定性聯合最佳化及介入條件已有先例。2.2：引用多目標演化重排與種群初始化。2.3：引用開始提前、開始延後與完工延後的穩定性定義。2.5表1：列為效率與時間穩定性的直接相關研究。',
    '作者接受稿PDF pp.8–15，Sec.3式(1)–(5)，尤以式(5)穩定性；pp.19–20 Sec.4.2.3–4.2.4初始化；pp.22–24 Sec.4.3偏好選解。',
    '加權遲交不同於本文TD；穩定性不含本文Flip／MC。事件修復用於種群初始化，不等於Gate選擇三種修改模式。'
  ],
  Smit2025: [
    '綜述；JSP／FJSP；GNN；表示與動作分類；公平比較；計算成本',
    '綜述圖神經網路求解JSP及其變形的研究，分類圖表示、建構式／改進式策略、動作粒度、目標及評估條件。',
    '釐清GNN排程研究如何比較，以及不同問題、基準、目標與運算預算造成的限制與研究缺口。不是提出本文Gate求解器。',
    '2.4：不能只靠網路名稱判定優劣，須交代表示、策略、目標與計算條件。3.8：要求分開列報下層預訓練、高層訓練與測試推論成本，公開測試實例及到達序列。',
    '作者arXiv v3：Sec.2／PDF pp.5–7分類；Sec.4.2.2／p.14行動；Sec.5.1／pp.30–31比較限制；Sec.5.2及6／pp.31–35成本。',
    '綜述觀察不是本文方法有效或新穎的實證；正式出版年2025，預印本及DOI字串中的2024不應取代正式年份。'
  ],
  Song2022: [
    '靜態FJSP；異質圖；GNN；PPO；工序—機台配對；下層求解器',
    '以異質圖表示工序、機台及相互關係，由GNN產生嵌入，再用PPO對可行工序—機台配對評分，逐步建構排程。',
    '靜態FJSP的工序排序與可替代機台指派，主要目標為最小化最大完工時間。',
    '1.1、2.1：作為FJSP聯合決策與異質圖表示的例子。2.4：配對行動是本文下層表示依據。3.4：借用配對決策概念，但改成快照中可排定配對並重建狀態及遮罩。',
    '2022年作者接受稿Sec.III–VI／PDF pp.1–10及附錄：FJSP、異質圖、配對行動、PPO。CIIE書目採正式2023卷期。',
    '未直接包含本文TD、穩定性、釋放或三模式限制；原文立即可開工配對不等於本文快照可排定配對。內部鍵Song2022不代表正式出版年。'
  ],
  Sutton1999: [
    '強化學習理論；時間抽象；options；半馬可夫決策過程；HRL',
    '以啟動集合、內部策略及終止條件定義options，建立多步策略與SMDP的關係，討論持續時間下的價值更新與折扣。',
    '一般強化學習中如何將跨多步行動與單步行動放進共同決策架構，支援時間抽象。不是FJSP專用演算法。',
    '2.5：提供options、多步策略及半馬可夫決策過程的時間抽象基礎，用於定位本文階層決策。第3章有相近建模，但未再次直接標註[18]，因此不算另一處明示引用。',
    '42頁作者稿Sec.2／PDF pp.7–9 options；Sec.3定理1／pp.10–11 SMDP；Sec.3式(6)–(12)／pp.11–13持續時間折扣。既有紀錄以頁面影像核對。',
    '摘要觀察不自動具有Markov充分性；四個模式名稱亦不足以證明完整option定義或收斂條件。'
  ],
  Tassel2021: [
    '靜態JSP；RL環境；PPO；No-Op；動作遮罩；單實例訓練',
    '建立可選工單或No-Op的JSP強化學習環境，結合法律動作遮罩、領域剪枝與MLP／PPO，使用加工量與機台閒置空洞回饋，對每個實例限時訓練取最佳排程。',
    '標準JSP的最大完工時間改善，以及如何設計等待動作、有效時間推進與可探索排程空間。',
    '2.4：引用No-Op、遮罩、領域規則與回饋設計，區分派工等待和本文HOLD；說明單實例訓練不同於離線預訓練後推論。3.8：要求逐實例訓練成本計入求解預算。',
    '作者arXiv v1 PDF p.3 Basic Environment；pp.3–4 Search-space Reduction；pp.4–5 Reward；pp.6–7 Training Process與Comparison。',
    'No-Op不是新工單釋放池HOLD；實驗不是動態FJSP穩定性效果。CIIE採arXiv預印本版本，不能虛構期刊卷期。'
  ],
  Tiacci2024: [
    '動態FJSP；新工單到達；離散事件模擬；RL環境；事件時鐘；評估方法',
    '以物件導向Java建立代理式離散事件模擬器，提供可調狀態、派工規則與獎勵的DRL介面；以數值實驗比較事件模擬與特定數值近似的差異。',
    '動態FJSP訓練及測試中，如何維持工單到達、實際開工、完工與前置條件的正確事件順序，避免錯誤時間近似扭曲狀態和獎勵。',
    '2.2：批判以機台尾端平均值代替當前時間或將指派立即視為完工的近似。3.2：支持本文依實際事件推進時鐘、僅在實際完工後更新完成狀態。',
    'Sec.4、4.1–4.3：DES／數值近似及限制；Sec.5–5.1比較條件；Sec.6.1–6.2模擬器與事件圖；Sec.8結論。',
    '當前模擬器以新工單到達為動態來源；未將引言的故障例子視為已實作功能。不提供本文穩定性成本或多模式Gate的效果證據。'
  ],
  Vieira2003: [
    '綜述與框架；重排程；觸發政策；局部修復／完整重排；穩定性／穩健性',
    '建立製造重排程的策略、政策與方法分類框架，整理週期性、事件驅動、混合觸發，以及右移、部分重排與完整重排等更新方式。',
    '製造排程遭擾動後，如何区分何時重排、如何重排及如何評估績效、穩定性和穩健性。',
    '1.1：比較原排程與更新排程的穩定性觀點。1.2：區分觸發時機政策與修復／重建方法。2.2：引用三種觸發政策和更新方法。2.3：區分安排變動的穩定性與擾動後維持績效的穩健性。',
    '作者機構原稿PDF pp.7–15、17–24：策略／政策／方法框架，觸發政策、局部與完整重排，穩定性及穩健性。',
    '分類框架不是四模式Gate的直接實驗，也未提供本文ASD、Flip、MC的具體係數。'
  ],
  Wang2024: [
    '靜態FJSP；雙重注意力；GNN；PPO；工序—機台配對',
    'DANIEL以工序注意力描述前後序關係，以機台注意力描述機台對共同可加工工序的競爭，整合配對與全局特徵，以PPO學習配對評分。',
    '所有工件在起始時刻到達的靜態FJSP，联合選擇工序與加工機台以最小化最大完工時間。',
    '2.1：引用雙重注意力擷取工序關係及機台競爭，指出靜態FJSP求解器仍需額外動態控制規則。2.4：配對行動可作為下層表示依據，但本文需重建保留舊安排的遮罩。',
    '作者稿Sec.II.A／PDF p.3全部工件起始到達；Sec.III.A／pp.4–5配對動作；Sec.III.B–D／pp.5–6 DANIEL與PPO；Sec.V／p.10。',
    '未處理本文到達Buffer、TD、穩定性或四模式控制。正式卷期年2024，不因arXiv或DOI含2023而改用2023。'
  ],
  Wu2023: [
    '動態FJSP；隨機新工單到達；HRL；DDQN；多目標；目標選擇；複合派工規則',
    '採階層DDQN，高層在六種目標／回饋形式中選擇，下層從七種複合派工規則中選擇，以回饋方向控制多目標權衡。',
    '新工單陸續到達的DFJSP，聯合考慮最大完工時間與總遲交。',
    '1.2：階層學習可分成高層目標選擇及下層規則選擇。2.5及表1：多目標階層控制已有前例，本文差異應落在釋放及修改模式，而非僅代理層數或多目標。',
    'Sec.2／PDF pp.6–7問題式(1)–(6)；Sec.3.2架構；Sec.3.5／pp.16–17及Table 2目標形式；Sec.4.1／p.18新單生成。',
    '未包含本文舊排程ASD／Flip／MC；高層選回饋方向不等於選釋放或修改自由度。第一作者為Zufa Wu，與Wu2025不同。'
  ],
  Wu2025: [
    '動態FJSP；機台故障；重排程；HRL；IDDQN-II；多目標；交期；換機穩定性',
    '以階層IDDQN-II分離工單規則與機台規則選擇，結合稠密及稀疏回饋，透過自適應權重產生Pareto解。',
    '機台故障後的彈性零工重排程，雙目標為總遲交及相對原排程的換機工序數；正常加工中作業繼續，故障中斷工序須重新加工。',
    '1.2：故障重排已有DRL兼顧遲交與換機。2.3：作為強化學習結合穩定性取捨的直接先例。2.5及表1：高層控制對象與本文不同，不能宣稱首次結合DRL與穩定性。',
    'Sec.2.1／PDF p.4故障規則；Sec.2.2式(1)–(3)／p.5 TD與machine offset；Sec.3／pp.7–13階層IDDQN-II、回饋與權重。',
    '未納入急單插入；換機數相對初始指派，不同於本文每次釋放累積MC。目標依主要公式列TD，未沿用結論中不一致的makespan用語。第一作者為Rui Wu。'
  ],
  Zhang2020: [
    '靜態JSP；析取圖；GIN；PPO；直接工序派工；差分獎勵',
    '以修改後析取圖及圖同構網路（GIN）抽取工序／全圖嵌入，採PPO直接選擇可排工序；以相鄰最大完工時間下界差構成獎勵。',
    '固定工序加工機台的靜態JSP，以最小化最大完工時間為目標，學習能用於未見實例的派工政策。',
    '2.4：引用析取圖、GIN與直接工序選擇，區分標準JSP與FJSP的配對動作。3.5：對照其在初始下界固定、γ＝1時的差分回報關係，說明本文多項獎勵不能直接移用目標等價結論。',
    '作者arXiv稿Sec.3–4.1／PDF pp.3–4問題、動作與差分回饋；Sec.4.2／p.5 GIN；Sec.4.3及5／p.6 PPO；Sec.6／p.9。',
    '不處理替代機台、隨機到達或排程穩定性；差分等價須滿足原文條件。正式來源為NeurIPS會議，不虛構期刊或會議DOI。'
  ]
};

const rankings = {
  An2023: ['Q1', 'Q1', 'JCR與SJR皆為Q1。'],
  Aytug2005: ['Q1', 'Q1', 'JCR與SJR皆為Q1。'],
  Burke2013: ['Q2', 'Q1', 'JCR為Q2；SJR為Q1。'],
  Chang2022: ['Q3', 'Q2', 'JCR為Q3；SJR／Scopus相關指標為Q2，不能直接寫成Q1。'],
  Dietterich2000: ['Q2', 'Q1', 'JCR為Q2；SJR為Q1。'],
  Fuladi2024: ['Q2', 'Q2', 'JCR與SJR為Q2。'],
  Gao2006: ['不適用', '不適用', 'GECCO會議論文，沒有期刊JCR／SJR分區。'],
  Lei2024: ['Q1', 'Q1', 'IEEE Transactions on Industrial Informatics的JCR與SJR皆為Q1。'],
  Oh2022: ['Q1', 'Q1', 'JCR與SJR皆為Q1。'],
  Ouelhadj2009: ['Q3', 'Q1–Q2', 'Journal of Scheduling的JCR為Q3；SJR依學科分類約為Q1或Q2。'],
  Park2021: ['Q1', 'Q1', 'JCR與SJR皆為Q1。'],
  Pujawan2004: ['Q1', 'Q1', 'JCR與SJR皆為Q1。'],
  Ren2024: ['Q1', 'Q1', 'JCR與SJR皆為Q1。'],
  Schulman2017: ['不適用', '不適用', 'arXiv預印本，沒有期刊JCR／SJR分區。'],
  ShenYao2015: ['Q1', 'Q1', 'Information Sciences的JCR與SJR皆為Q1。'],
  Smit2025: ['Q1', 'Q1', 'Computers & Operations Research的JCR與SJR皆為Q1。'],
  Song2022: ['Q1', 'Q1', 'IEEE Transactions on Industrial Informatics的JCR與SJR皆為Q1。'],
  Sutton1999: ['Q1', 'Q1', 'Artificial Intelligence的JCR與SJR皆為Q1。'],
  Tassel2021: ['不適用', '不適用', 'arXiv預印本，沒有期刊JCR／SJR分區。'],
  Tiacci2024: ['Q2', 'Q1', 'JCR為Q2；SJR為Q1。'],
  Vieira2003: ['Q3', 'Q1–Q2', 'Journal of Scheduling的JCR為Q3；SJR依學科分類約為Q1或Q2。'],
  Wang2024: ['Q1', 'Q1', 'IEEE Transactions on Neural Networks and Learning Systems的JCR與SJR皆為Q1。'],
  Wu2023: ['Q3', 'Q2', 'JCR為Q3；SJR／Scopus相關指標為Q2。'],
  Wu2025: ['Q3', 'Q2', 'JCR為Q3；SJR／Scopus相關指標為Q2。'],
  Zhang2020: ['不適用', '不適用', 'NeurIPS會議論文，沒有期刊JCR／SJR分區。']
};

// Consistent Traditional Chinese terminology in the authored synthesis.
const normalizeZh = s => s.replaceAll('较','較').replaceAll('时间','時間').replaceAll('离散','離散').replaceAll('资源','資源').replaceAll('法律動作','合法動作').replaceAll('区分','區分').replaceAll('联合','聯合');
const headers = ['CIIE參考文獻順序','文獻標題','作者（完整名單）','期刊／會議／預印本來源','JCR 2024 分區','SJR 2024 分區','分區判定與備註','分類（本表整理）','文獻使用的方法','文獻解決的問題與目標','CIIE內文引用用途','引用論述位置','CIIE引用原句與段落上下文','原文依據章節／頁碼','引用界線與注意事項','出版年份','DOI／原文連結','CIIE來源文件與定位說明'];
const rows = source.references.map((ref,index) => {
  const number = index + 1;
  const parts = ref.reference.match(/^(.*?)\s*\((\d{4})\)\.\s*“(.*?)”\s*(.*)$/u);
  assert(parts, `Cannot parse bibliography ${number}`);
  const [,authors,year,rawTitle,tail] = parts;
  const title = rawTitle.replace(/\.$/,'');
  const venue = tail.split(/\s+doi:|\s+https?:/)[0].replace(/\.$/,'');
  const notes = analysis[ref.key];
  assert(notes?.length===6, `Missing analysis ${ref.key}`);
  const ranking = rankings[ref.key];
  assert(ranking?.length===3, `Missing ranking ${ref.key}`);
  const occurrences = source.citations[String(number)];
  const positions = occurrences.map((o,i)=>`(${i+1}) ${o.location}`).join('\n');
  const quotes = occurrences.map((o,i)=>`(${i+1}) ${o.text}`).join('\n\n');
  return [number,title,authors,venue,ranking[0],ranking[1],normalizeZh(ranking[2]),...notes.slice(0,4).map(normalizeZh),positions,quotes,normalizeZh(notes[4]),normalizeZh(notes[5]),Number(year),ref.doi ? `https://doi.org/${ref.doi}` : (ref.original_url || (ref.key==='Zhang2020' ? 'https://papers.nips.cc/paper/2020/hash/11958dfee29b6709f48a9ba0387a2431-Abstract.html' : 'https://arxiv.org/abs/1707.06347')),`${source.manuscript}\n${source.note}\n對照PDF：${source.pdf}`];
});

assert.equal(rows.length,25);
assert.equal(new Set(rows.map(r=>r[1])).size,25);
assert(rows.every((r,i)=>r.length===headers.length && r[0]===i+1 && r.every(v=>v!=='' && v!==undefined)));
const workbook = Workbook.create();
const sheet = workbook.worksheets.add('文獻引用對照');
sheet.getRange('A1:R26').values = [headers,...rows];
workbook.recalculate();
console.log((await workbook.inspect({kind:'table',range:'文獻引用對照!A1:D4',include:'values',tableMaxRows:4,tableMaxCols:4,maxChars:1700})).ndjson);
const outputValues = sheet.getRange('A1:R26').values;
assert.deepEqual(outputValues,[headers,...rows]);
// CSV has no formatting or formulas. Serialize verified cell values as RFC 4180
// quoted fields with UTF-8 BOM for Chinese text in Windows Excel.
const quote = value => '"' + String(value).replaceAll('"','""') + '"';
const csv = '\uFEFF' + outputValues.map(row=>row.map(quote).join(',')).join('\r\n') + '\r\n';
const out = path.join(root,'CIIE_25篇文獻分類與引用對照.csv');
await fs.writeFile(out,csv,{encoding:'utf8'});
console.log(JSON.stringify({output:out,references:rows.length,columns:headers.length,citationOccurrences:Object.values(source.citations).reduce((n,x)=>n+x.length,0),encoding:'UTF-8 BOM'}));
