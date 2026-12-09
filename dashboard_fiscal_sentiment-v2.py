"""
Dashboard Interativo v2 (Estável): Does Fiscal Sentiment Matter for Sovereign Risk? (2004–2026)
==============================================================================================
Versão otimizada para execução tanto em nuvem (Streamlit Community Cloud) quanto localmente:
- Zero dependência de matplotlib ou jinja2 para estilização de tabelas e exportação LaTeX
- Compatibilidade total com Plotly 5.x e 6.x em eixos temporais
- Fallback automático SSL para certificados ICP-Brasil (.gov.br / .bcb.gov.br)
- Motor NLP Dual-Mode (Léxico Fiscal Contextualizado + FinBERT-PT-BR opcional)
- Econometria completa: PCA, OLS (Newey-West HAC), IV-GMM (Teste F 1º Estágio + Teste J),
  Interação de Corroboração (CBB x MIN), Hiato de Cheap Talk e Projeções Locais de Jordà.
"""

import io
import re
import time
import warnings
import urllib3
import requests
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import streamlit as st

warnings.filterwarnings("ignore")
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ==============================================================================
# CONFIGURAÇÃO DA PÁGINA E ESTILO VISUAL
# ==============================================================================
st.set_page_config(
    page_title="Fiscal Sentiment & Sovereign Risk (2004–2026)",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        font-size: 1.85rem;
        font-weight: 700;
        color: #1B365D;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #4A5568;
        margin-bottom: 1.2rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.40rem;
        color: #1B365D;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

HEADERS = {"User-Agent": "Mozilla/5.0 (Academic Research Pipeline; UFF Economics)"}


def safe_get(url, timeout=12):
    """Requisição HTTP resiliente com fallback automático para certificados ICP-Brasil."""
    try:
        return requests.get(url, headers=HEADERS, timeout=timeout, verify=True)
    except requests.exceptions.SSLError:
        return requests.get(url, headers=HEADERS, timeout=timeout, verify=False)


# ==============================================================================
# 1. MOTOR NLP UNIFICADO (LÉXICO FISCAL CONTEXTUALIZADO + FINBERT-PT-BR)
# ==============================================================================
FRASES_POSITIVAS_FISCAIS = [
    "superávit primário", "superavit primario", "queda do déficit", "redução do déficit",
    "reducao do deficit", "contenção de despesas", "contencao de despesas",
    "consolidação fiscal", "consolidacao fiscal", "equilíbrio fiscal", "equilibrio fiscal",
    "cumprimento da meta", "meta fiscal cumprida", "redução da dívida", "reducao da divida",
    "queda da dívida bruta", "melhora fiscal", "ajuste fiscal", "responsabilidade fiscal",
    "controle de gastos", "corte de gastos", "contingenciamento", "resultado positivo",
    "aumento da arrecadação", "arrecadação recorde", "solvência", "sustentabilidade da dívida",
    "arcabouço fiscal aprovado", "disciplina fiscal", "economia de despesas"
]

FRASES_NEGATIVAS_FISCAIS = [
    "déficit primário", "deficit primario", "aumento do déficit", "expansão do déficit",
    "alta da dívida", "crescimento da dívida bruta", "elevação da dívida",
    "deterioração fiscal", "risco fiscal", "descontrole fiscal", "rombo fiscal",
    "descumprimento da meta", "revisão da meta", "afrouxamento fiscal",
    "aumento de despesas obrigatórias", "explosão de gastos", "pressão fiscal",
    "frustração de receitas", "queda da arrecadação", "crédito extraordinário",
    "estouro do teto", "fura-teto", "incerteza fiscal", "dominância fiscal",
    "déficit nominal elevado", "piora do resultado"
]


class AnalisadorSentimentoUnificado:
    def __init__(self, modo="lexico", model_name="lucas-lima/finbert-pt-br"):
        self.modo = modo
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.device = None
        self.status_msg = "Léxico Fiscal Contextualizado (Ativo)"

        if modo == "finbert":
            try:
                import torch
                from transformers import AutoTokenizer, AutoModelForSequenceClassification

                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
                self.model.eval()
                self.status_msg = f"FinBERT-PT-BR ativo ({self.device})"
            except Exception as exc:
                self.modo = "lexico"
                self.status_msg = f"Fallback para Léxico Fiscal ({exc})"

    def _score_lexico(self, texto):
        txt = texto.lower()
        pos_hits = sum(txt.count(expr) for expr in FRASES_POSITIVAS_FISCAIS)
        neg_hits = sum(txt.count(expr) for expr in FRASES_NEGATIVAS_FISCAIS)
        total = pos_hits + neg_hits
        if total == 0:
            return 100.0
        polaridade = (pos_hits - neg_hits) / (total + 2.0)
        return float(np.clip((polaridade + 1.0) * 100.0, 0.0, 200.0))

    def _score_finbert_chunk(self, texto_bloco):
        import torch

        inputs = self.tokenizer(
            texto_bloco,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

        id2label = self.model.config.id2label
        p_pos, p_neg = 0.0, 0.0
        for idx, lbl in id2label.items():
            low = lbl.lower()
            if "pos" in low:
                p_pos = float(probs[idx])
            elif "neg" in low:
                p_neg = float(probs[idx])
        return p_pos - p_neg

    def calcular_sentimento(self, texto, tamanho_bloco=350):
        if not isinstance(texto, str) or len(texto.strip()) < 20:
            return np.nan

        if self.modo == "lexico" or self.model is None:
            return self._score_lexico(texto)

        palavras = texto.split()
        blocos = [
            " ".join(palavras[i : i + tamanho_bloco])
            for i in range(0, len(palavras), tamanho_bloco)
        ]
        pols = [self._score_finbert_chunk(b) for b in blocos]
        media_pol = float(np.mean(pols))
        return float(np.clip((media_pol + 1.0) * 100.0, 0.0, 200.0))


# ==============================================================================
# 2. COLETORES REAIS INTEGRADOS (BCB SGS, FRED, NOTAS BCB, GOV.BR E GDELT)
# ==============================================================================
def coletar_macro_bcb_fred(inicio="2004-03-01", fim="2026-12-31"):
    from bcb import sgs

    series_sgs = {
        "Debt": 4537,
        "External_debt": 11407,
        "GDP_12m": 4382,
        "Selic": 4189,
        "IPCA": 13522,
        "Reserves": 3546,
        "GDP_USD": 4192,
        "Exch_rate": 3696,
        "Ibov": 7845,
        "budget_balance": 5793,
    }

    df_bcb = sgs.get(series_sgs, start=inicio, end=fim).resample("ME").last()
    df_bcb["Real_ir"] = df_bcb["Selic"] - df_bcb["IPCA"]
    df_bcb["Reserves_GDP"] = (df_bcb["Reserves"] / df_bcb["GDP_USD"]) * 100.0
    df_bcb["budget_balance"] = df_bcb["budget_balance"] * -1.0
    df_bcb["Real_GDP"] = df_bcb["GDP_12m"] / (1.0 + df_bcb["IPCA"] / 100.0)
    df_bcb["Growth"] = df_bcb["Real_GDP"].pct_change(12) * 100.0
    df_bcb.index = df_bcb.index.to_period("M")

    ff = pd.read_csv(
        "https://fred.stlouisfed.org/graph/fredgraph.csv?id=FEDFUNDS",
        parse_dates=["DATE"],
        index_col="DATE",
    )
    ff["Intl_rate"] = pd.to_numeric(ff["FEDFUNDS"], errors="coerce")
    ff = ff[["Intl_rate"]].resample("ME").last()

    vix = pd.read_csv(
        "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS",
        parse_dates=["DATE"],
        index_col="DATE",
    )
    vix["Vix"] = pd.to_numeric(vix["VIXCLS"], errors="coerce")
    vix = vix[["Vix"]].resample("ME").mean()

    df_glob = ff.join(vix, how="outer")
    df_glob.index = df_glob.index.to_period("M")

    df_macro = df_bcb.join(df_glob, how="left").reset_index()
    df_macro.rename(columns={"Date": "ano_mes", "index": "ano_mes"}, inplace=True)
    return df_macro


def coletar_notas_bcb_reais(ano_ini=2004, ano_fim=2026, progress_callback=None):
    from bs4 import BeautifulSoup
    from pypdf import PdfReader

    registros = []
    total_meses = max((ano_fim - ano_ini + 1) * 12, 1)
    passo = 0

    for ano in range(ano_ini, ano_fim + 1):
        for mes in range(1, 13):
            passo += 1
            if progress_callback and passo % 6 == 0:
                progress_callback(min(passo / total_meses, 1.0), f"Coletando Notas BCB: {ano}-{mes:02d}")

            texto = ""
            url_html = f"https://www.bcb.gov.br/estatisticas/estatisticasfiscais?ano={ano}&mes={mes:02d}"
            try:
                r = safe_get(url_html, timeout=10)
                if r.status_code == 200:
                    soup = BeautifulSoup(r.text, "html.parser")
                    for tag in soup(["table", "script", "style", "nav", "footer"]):
                        tag.decompose()
                    paragrafos = [
                        p.get_text(" ", strip=True)
                        for p in soup.select("main p, article p, div.conteudo p")
                        if len(p.get_text(strip=True)) > 45
                    ]
                    texto = " ".join(paragrafos)

                if len(texto) < 200:
                    url_pdf = f"https://www.bcb.gov.br/ftp/notaecon/ni{ano}{mes:02d}fp.pdf"
                    r_pdf = safe_get(url_pdf, timeout=10)
                    if r_pdf.status_code == 200 and r_pdf.content[:4] == b"%PDF":
                        reader = PdfReader(io.BytesIO(r_pdf.content))
                        paginas = [pg.extract_text() or "" for pg in reader.pages[:4]]
                        texto = " ".join(paginas)

                texto = re.sub(r"\s+", " ", texto).strip()
                if len(texto) > 120:
                    registros.append(
                        {
                            "ano_mes": pd.Period(f"{ano}-{mes:02d}", freq="M"),
                            "texto_bcb": texto,
                        }
                    )
                time.sleep(0.1)
            except Exception:
                continue

    return pd.DataFrame(registros)


TERMOS_FISCAIS = [
    "fiscal", "dívida pública", "superávit", "déficit", "resultado primário",
    "arcabouço", "teto de gastos", "orçamento", "ldo", "loa", "contingenciamento",
    "tesouro nacional", "meta fiscal", "ajuste fiscal", "responsabilidade fiscal",
]


def coletar_noticias_ministerio_reais(paginas_max=60, progress_callback=None):
    from bs4 import BeautifulSoup

    base_url = "https://www.gov.br/fazenda/pt-br/assuntos/noticias"
    registros = []

    for pag in range(paginas_max):
        if progress_callback and pag % 3 == 0:
            progress_callback(min((pag + 1) / paginas_max, 1.0), f"Raspando Ministério da Fazenda (pág. {pag + 1}/{paginas_max})")

        url = f"{base_url}?b_start:int={pag * 30}"
        try:
            r = safe_get(url, timeout=10)
            if r.status_code != 200:
                break
            soup = BeautifulSoup(r.text, "html.parser")
            itens = soup.select("article.tileItem")
            if not itens:
                break

            for item in itens:
                a_tag = item.select_one("h2.tileHeadline a")
                dt_tag = item.select_one("span.summary-view-icon")
                if not a_tag or not dt_tag:
                    continue

                titulo = a_tag.get_text(strip=True)
                link = a_tag["href"]
                data_match = re.search(r"\d{2}/\d{2}/\d{4}", dt_tag.get_text())
                if not data_match:
                    continue

                art_r = safe_get(link, timeout=10)
                art_soup = BeautifulSoup(art_r.text, "html.parser")
                corpo = art_soup.select_one("div#parent-fieldname-text")
                texto_corpo = corpo.get_text(" ", strip=True) if corpo else ""
                full_text = f"{titulo}. {texto_corpo}"

                if any(t in full_text.lower() for t in TERMOS_FISCAIS):
                    dt = pd.to_datetime(data_match.group(0), format="%d/%m/%Y")
                    registros.append(
                        {
                            "ano_mes": dt.to_period("M"),
                            "texto": full_text,
                        }
                    )
                time.sleep(0.08)
        except Exception:
            continue

    df_raw = pd.DataFrame(registros)
    if df_raw.empty:
        return pd.DataFrame(columns=["ano_mes", "texto_min", "VOL_MIN"])

    return (
        df_raw.groupby("ano_mes")
        .agg(
            texto_min=("texto", lambda x: " ".join(x)),
            VOL_MIN=("texto", "count"),
        )
        .reset_index()
    )


def coletar_midia_gdelt_reais(ano_ini=2017, ano_fim=2026, progress_callback=None):
    registros = []
    query = '(fiscal OR "divida publica" OR "resultado primario" OR "arcabouco fiscal") sourcecountry:BR'
    total = max((ano_fim - ano_ini + 1) * 12, 1)
    passo = 0

    for ano in range(ano_ini, ano_fim + 1):
        for mes in range(1, 13):
            passo += 1
            if progress_callback and passo % 6 == 0:
                progress_callback(min(passo / total, 1.0), f"Coletando Mídia GDELT: {ano}-{mes:02d}")

            start_dt = f"{ano}{mes:02d}01000000"
            end_dt = f"{ano}{mes:02d}28235959"
            url = (
                "https://api.gdeltproject.org/api/v2/doc/doc"
                f"?query={requests.utils.quote(query)}"
                f"&mode=ToneChart&format=json&startdatetime={start_dt}&enddatetime={end_dt}"
            )
            try:
                r = safe_get(url, timeout=10)
                if r.status_code == 200:
                    bins = r.json().get("tonechart", [])
                    if bins:
                        tot_arts = sum(b["count"] for b in bins)
                        tom = sum(b["bin"] * b["count"] for b in bins) / max(tot_arts, 1)
                        score_200 = float(np.clip((tom / 10.0 + 1.0) * 100.0, 0.0, 200.0))
                        registros.append(
                            {
                                "ano_mes": pd.Period(f"{ano}-{mes:02d}", freq="M"),
                                "FISCAL_SENT_MEDIA": score_200,
                                "VOL_MEDIA": tot_arts,
                            }
                        )
                time.sleep(0.15)
            except Exception:
                continue

    return pd.DataFrame(registros)


def executar_pipeline_real_unificado(
    ano_ini_bcb=2018,
    ano_fim=2026,
    paginas_fazenda=30,
    ano_ini_gdelt=2018,
    modo_nlp="lexico",
    df_base_existente=None,
    progress_bar=None,
    status_box=None,
):
    df_out = df_base_existente.copy() if df_base_existente is not None else gerar_base_calibrada()
    meses_macro = 0

    if status_box:
        status_box.info("Etapa 1/5: Baixando séries macroeconômicas oficiais (BCB SGS + FRED)...")
    try:
        df_macro = coletar_macro_bcb_fred(inicio="2004-03-01", fim=f"{ano_fim}-12-31")
        cols_macro = [c for c in df_macro.columns if c != "ano_mes" and c in df_out.columns]
        df_out = df_out.drop(columns=cols_macro).merge(df_macro, on="ano_mes", how="left")
        meses_macro = int(df_macro["Debt"].notna().sum())
    except Exception:
        meses_macro = 0

    if status_box:
        status_box.info("Etapa 2/5: Coletando Notas Padronizadas de Estatísticas Fiscais do BCB...")
    df_bcb_txt = coletar_notas_bcb_reais(
        ano_ini=ano_ini_bcb,
        ano_fim=ano_fim,
        progress_callback=lambda p, m: progress_bar.progress(p, text=m) if progress_bar else None,
    )

    if status_box:
        status_box.info("Etapa 3/5: Coletando Comunicados Fiscais do Ministério da Fazenda / Economia...")
    df_min_txt = coletar_noticias_ministerio_reais(
        paginas_max=paginas_fazenda,
        progress_callback=lambda p, m: progress_bar.progress(p, text=m) if progress_bar else None,
    )

    if status_box:
        status_box.info("Etapa 4/5: Coletando Tom Fiscal da Imprensa Especializada (GDELT 2.0)...")
    df_midia = coletar_midia_gdelt_reais(
        ano_ini=ano_ini_gdelt,
        ano_fim=ano_fim,
        progress_callback=lambda p, m: progress_bar.progress(p, text=m) if progress_bar else None,
    )

    if status_box:
        status_box.info(f"Etapa 5/5: Calculando escores NLP ({modo_nlp}) e consolidando base...")
    nlp = AnalisadorSentimentoUnificado(modo=modo_nlp)

    if not df_bcb_txt.empty:
        df_bcb_txt["FISCAL_SENT_CBB_REAL"] = df_bcb_txt["texto_bcb"].apply(nlp.calcular_sentimento)
        df_out = df_out.merge(df_bcb_txt, on="ano_mes", how="left", suffixes=("", "_novo"))
        mask_bcb = df_out["FISCAL_SENT_CBB_REAL"].notna()
        df_out.loc[mask_bcb, "FISCAL_SENT_CBB"] = df_out.loc[mask_bcb, "FISCAL_SENT_CBB_REAL"]
        df_out.loc[mask_bcb, "texto_bcb"] = df_out.loc[mask_bcb, "texto_bcb_novo"]
        df_out.drop(columns=["FISCAL_SENT_CBB_REAL", "texto_bcb_novo"], errors="ignore", inplace=True)

    if not df_min_txt.empty:
        df_min_txt["FISCAL_SENT_MIN_REAL"] = df_min_txt["texto_min"].apply(nlp.calcular_sentimento)
        df_out = df_out.merge(df_min_txt, on="ano_mes", how="left", suffixes=("", "_novo"))
        mask_min = df_out["FISCAL_SENT_MIN_REAL"].notna()
        df_out.loc[mask_min, "FISCAL_SENT_MIN"] = df_out.loc[mask_min, "FISCAL_SENT_MIN_REAL"]
        df_out.loc[mask_min, "texto_min"] = df_out.loc[mask_min, "texto_min_novo"]
        df_out.loc[mask_min, "VOL_MIN"] = df_out.loc[mask_min, "VOL_MIN_novo"]
        df_out.drop(columns=["FISCAL_SENT_MIN_REAL", "texto_min_novo", "VOL_MIN_novo"], errors="ignore", inplace=True)

    if not df_midia.empty:
        df_out = df_out.merge(df_midia[["ano_mes", "FISCAL_SENT_MEDIA"]], on="ano_mes", how="left", suffixes=("", "_novo"))
        mask_med = df_out["FISCAL_SENT_MEDIA_novo"].notna()
        df_out.loc[mask_med, "FISCAL_SENT_MEDIA"] = df_out.loc[mask_med, "FISCAL_SENT_MEDIA_novo"]
        df_out.drop(columns=["FISCAL_SENT_MEDIA_novo"], errors="ignore", inplace=True)

    validos = df_out[["FISCAL_SENT_CBB", "FISCAL_SENT_MIN"]].dropna()
    if len(validos) > 10:
        Z = StandardScaler().fit_transform(validos)
        pc1 = PCA(n_components=1).fit_transform(Z).ravel()
        if np.corrcoef(pc1, validos["FISCAL_SENT_CBB"])[0, 1] < 0:
            pc1 = -pc1
        df_out.loc[validos.index, "FISCAL_SENT"] = np.clip(100.0 + (pc1 / np.std(pc1)) * 22.0, 0.0, 200.0)

    df_out["CHEAP_TALK"] = np.maximum(0.0, df_out["FISCAL_SENT_MIN"] - df_out["FISCAL_SENT_CBB"])
    df_out["DISSONANCE"] = np.abs(df_out["FISCAL_SENT_CBB"] - df_out["FISCAL_SENT_MIN"])

    relatorio = {
        "nlp_status": nlp.status_msg,
        "meses_macro_reais": meses_macro,
        "meses_bcb_reais": int(len(df_bcb_txt)),
        "meses_min_reais": int(len(df_min_txt)),
        "meses_midia_reais": int(len(df_midia)),
    }
    return df_out, relatorio


# ==============================================================================
# 3. GERADOR DE BASE CALIBRADA (EXECUÇÃO IMEDIATA SEM DEPENDÊNCIAS EXTERNAS)
# =====================================
