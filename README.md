# IT 職務家族適配度預測與 AI 職涯建議系統（KDD × MLOps）

結合 KDD 資料工程與 MLOps 雙模式容錯架構之職務適配預測系統（LinearSVC + Calibrated, Macro F1 = 0.7741, n = 72,700）。

## 本機啟動

```bash
pip install -r requirements.txt
streamlit run app.py
```
## 資料來源、分類依據與免責聲明

- **原始資料集來源：** 本專案採用 Kaggle 公開資料集 *LinkedIn Job Postings (2023–2024)* 之歷史招募快照（原始總量 1,348,454 筆，經五階段漏斗淨化收斂為 72,700 筆 IT 建模母體）。所有職缺內容、企業名稱與原始連結之權益均歸原刊登單位所有。
- **職務家族分類依據：** 6 大 IT 職務家族之職能定義與群聚劃分，係參照美國標準職業分類系統（**SOC**, Standard Occupational Classification）、美國勞工統計局（**BLS**, Bureau of Labor Statistics）及 **O*NET** 職業資訊網路。
- **方法論與技術致謝：** 系統架構依循 **KDD（資料庫知識發現）** 與 **MLOps（機器學習營運）** 雙軌規範設計，並採用 **Scikit-Learn**、**Streamlit** 與 **Google Gemini API** 建置。
- **推論邊界與免責聲明：** 本系統僅供學術研究與專題展示使用；延伸薪資分析僅限於美國有效年薪子集（$n = 7,635$），模型預測機率與 AI 職涯建議僅供個人職涯規劃參考，不構成任何招募錄取或薪資保證。