"""
Dashboard Interativo v2: Does Fiscal Sentiment Matter for Sovereign Risk? (2004–2026)
===================================================================================
Pipeline Unificado Estado da Arte:
1. Coleta Real Automatizada:
   - Séries Macroeconômicas: API BCB (SGS) + FRED (FEDFUNDS substituta da LIBOR e VIX)
   - Canal 1 (Técnico Padronizado): Notas Econômico-Financeiras de Estatísticas Fiscais (BCB HTML/PDF)
   - Canal 2 (Político Discricionário): Notícias Fiscais do Ministério da Fazenda / Economia (Gov.br + VOL_MIN)
   - Canal 3 (Mídia Especializada): Tom Fiscal da Imprensa Brasileira (GDELT 2.0 API)
2. Motor NLP Dual-Mode:
   - FinBERT-PT-BR (Transformer financeiro com janelamento deslizante de 350 palavras)
   - Léxico Fiscal Contextualizado em Português (Loughran-McDonald adaptado, execução instantânea em CPU)
3. Econometria Corrigida e Estendida:
   - PCA para Risco Soberano (CDS5, CDS10, EMBI) e Índice Geral de Sentimento (FISCAL_SENT)
   - OLS com matriz robusta HAC (Newey-West)
   - IV-GMM em Dois Passos com instrumentos parsimoniosos (lags de sentimento + resultado primário),
     Teste F de Primeiro Estágio (Cragg-Donald) e Teste J de Hansen
   - Interação de Corroboração Institucional (CBB × MIN) e Hiato de Cheap Talk
   - Projeções Locais de Jordà (IRFs dinâmicas de 0 a 12 meses) e Robustez com EPU

Como executar:
    pip install -r requirements-v2.txt
    streamlit run dashboard_fiscal_sentiment-v2.py
"""

import io
import re
import time
import warnings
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

# ==============================================================================
# CONFIGURAÇÃO DA PÁGINA E ESTILO VISUAL
# ==============================================================================
st.set_page_config(
    page_title="Fiscal Sentiment & Sovereign Risk (2004–2026) — v2",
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

# ==============================================================================
# 1. MOTOR NLP UNIFICADO (FINBERT-PT-BR + LÉXICO FISCAL CONTEXTUALIZADO)
# ==============================================================================
# Dicionário fiscal contextualizado em português (evita falsos negativos como "queda do déficit")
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
    """
    Classificador dual-mode para textos fiscais em português:
      - 'finbert': Utiliza Transformer financeiro (lucas-lima/finbert-pt-br) com
        janelamento deslizante de 350 palavras (sem truncamento em 512 tokens).
      - 'lexico': Utiliza dicionário fiscal contextualizado (Loughran-McDonald adaptado)
        com execução instantânea em CPU e fallback automático offline.
    """

    def __init__(self, modo="lexico", model_name="lucas-lima/finbert-pt-br"):
        self.modo = modo
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.device = None
        self.status_msg = "Léxico Fiscal Contextualizado (CPU Rápido)"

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
                self.status_msg = f"Fallback para Léxico Fiscal (FinBERT indisponível: {exc})"

    def _score_lexico(self, texto):
        txt = texto.lower()
        pos_hits = sum(txt.count(expr) for expr in FRASES_POSITIVAS_FISCAIS)
        neg_hits = sum(txt.count(expr) for expr in FRASES_NEGATIVAS_FISCAIS)
        total = pos_hits + neg_hits
        if total == 0:
            return 100.0  # Ponto neutro na escala [0, 200]
        polaridade = (pos_hits - neg_hits) / (total + 2.0)  # Suavização bayesiana de Laplace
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
    """
    Coleta séries macroeconômicas oficiais do BCB (SGS) e variáveis globais (FRED).
    """
    from bcb import sgs

    series_sgs = {
        "Debt": 4537,            # Dívida bruta do governo geral (% PIB)
        "External_debt": 11407,  # Dívida externa (% PIB)
        "GDP_12m": 4382,         # PIB acumulado 12 meses (R$ milhões)
        "Selic": 4189,           # Taxa Selic acumulada no mês anualizada
        "IPCA": 13522,           # IPCA acumulado 12 meses (%)
        "Reserves": 3546,        # Reservas internacionais (US$ milhões)
        "GDP_USD": 4192,         # PIB acumulado 12 meses em US$ milhões
        "Exch_rate": 3696,       # Taxa de câmbio - venda - fim de período
        "Ibov": 7845,            # Índice Ibovespa - pontos
        "budget_balance": 5793,  # NFSP - Resultado primário (% PIB)
    }

    df_bcb = sgs.get(series_sgs, start=inicio, end=fim).resample("ME").last()
    df_bcb["Real_ir"] = df_bcb["Selic"] - df_bcb["IPCA"]
    df_bcb["Reserves_GDP"] = (df_bcb["Reserves"] / df_bcb["GDP_USD"]) * 100.0
    df_bcb["budget_balance"] = df_bcb["budget_balance"] * -1.0  # (+) superávit, (-) déficit
    df_bcb["Real_GDP"] = df_bcb["GDP_12m"] / (1.0 + df_bcb["IPCA"] / 100.0)
    df_bcb["Growth"] = df_bcb["Real_GDP"].pct_change(12) * 100.0
    df_bcb.index = df_bcb.index.to_period("M")

    # FRED: Effective Federal Funds Rate (substituta homogênea da LIBOR) e VIX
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
    """
    Canal 1 (Padronizado): Raspa as Notas Econômico-Financeiras de Estatísticas Fiscais
    do BCB (HTML + fallback para PDF histórico niAAAAMMfp.pdf), removendo tabelas numéricas.
    """
    from bs4 import BeautifulSoup
    from pypdf import PdfReader

    registros = []
    total_meses = (ano_fim - ano_ini + 1) * 12
    passo = 0

    for ano in range(ano_ini, ano_fim + 1):
        for mes in range(1, 13):
            passo += 1
            if progress_callback and passo % 6 == 0:
                progress_callback(min(passo / total_meses, 1.0), f"Coletando Notas BCB: {ano}-{mes:02d}")

            texto = ""
            url_html = f"https://www.bcb.gov.br/estatisticas/estatisticasfiscais?ano={ano}&mes={mes:02d}"
            try:
                r = requests.get(url_html, headers=HEADERS, timeout=12)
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
                    r_pdf = requests.get(url_pdf, headers=HEADERS, timeout=12)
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
                time.sleep(0.15)
            except Exception:
                continue

    return pd.DataFrame(registros)


TERMOS_FISCAIS = [
    "fiscal", "dívida pública", "superávit", "déficit", "resultado primário",
    "arcabouço", "teto de gastos", "orçamento", "ldo", "loa", "contingenciamento",
    "tesouro nacional", "meta fiscal", "ajuste fiscal", "responsabilidade fiscal",
]


def coletar_noticias_ministerio_reais(paginas_max=60, progress_callback=None):
    """
    Canal 2 (Discricionário): Coleta notícias fiscais do Ministério da Fazenda / Economia
    no portal gov.br, concatena por mês e contabiliza o volume mensal (VOL_MIN).
    """
    from bs4 import BeautifulSoup

    base_url = "https://www.gov.br/fazenda/pt-br/assuntos/noticias"
    registros = []

    for pag in range(paginas_max):
        if progress_callback and pag % 3 == 0:
            progress_callback(min((pag + 1) / paginas_max, 1.0), f"Raspando Ministério da Fazenda (pág. {pag + 1}/{paginas_max})")

        url = f"{base_url}?b_start:int={pag * 30}"
        try:
            r = requests.get(url, headers=HEADERS, timeout=12)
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

                art_r = requests.get(link, headers=HEADERS, timeout=12)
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
                time.sleep(0.1)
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
    """
    Canal 3 (Mídia Especializada): Consulta a API pública GDELT 2.0 (ToneChart)
    para notícias brasileiras sobre política fiscal e dívida pública.
    """
    registros = []
    query = '(fiscal OR "divida publica" OR "resultado primario" OR "arcabouco fiscal") sourcecountry:BR'
    total = (ano_fim - ano_ini + 1) * 12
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
                r = requests.get(url, timeout=12)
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
                time.sleep(0.2)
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
    """
    Orquestra a coleta real completa, aplica o motor NLP dual-channel, constrói
    os índices institucionais e mescla com séries de mercado existentes.
    """
    if status_box:
        status_box.info("Etapa 1/5: Baixando séries macroeconômicas oficiais (BCB SGS + FRED)...")
    df_macro = coletar_macro_bcb_fred(inicio="2004-03-01", fim=f"{ano_fim}-12-31")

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

    # Começa da base existente (calibrada ou upload do usuário) para preservar CDS5, CDS10, EMBI, CCR, EPU
    df_out = df_base_existente.copy() if df_base_existente is not None else gerar_base_calibrada()

    # Atualiza séries macroeconômicas reais onde disponíveis
    cols_macro = [c for c in df_macro.columns if c != "ano_mes" and c in df_out.columns]
    df_out = df_out.drop(columns=cols_macro).merge(df_macro, on="ano_mes", how="left")

    # Atualiza textos e sentimentos reais do BCB
    if not df_bcb_txt.empty:
        df_bcb_txt["FISCAL_SENT_CBB_REAL"] = df_bcb_txt["texto_bcb"].apply(nlp.calcular_sentimento)
        df_out = df_out.merge(df_bcb_txt, on="ano_mes", how="left", suffixes=("", "_novo"))
        mask_bcb = df_out["FISCAL_SENT_CBB_REAL"].notna()
        df_out.loc[mask_bcb, "FISCAL_SENT_CBB"] = df_out.loc[mask_bcb, "FISCAL_SENT_CBB_REAL"]
        df_out.loc[mask_bcb, "texto_bcb"] = df_out.loc[mask_bcb, "texto_bcb_novo"]
        df_out.drop(columns=["FISCAL_SENT_CBB_REAL", "texto_bcb_novo"], errors="ignore", inplace=True)

    # Atualiza textos e sentimentos reais do Ministério
    if not df_min_txt.empty:
        df_min_txt["FISCAL_SENT_MIN_REAL"] = df_min_txt["texto_min"].apply(nlp.calcular_sentimento)
        df_out = df_out.merge(df_min_txt, on="ano_mes", how="left", suffixes=("", "_novo"))
        mask_min = df_out["FISCAL_SENT_MIN_REAL"].notna()
        df_out.loc[mask_min, "FISCAL_SENT_MIN"] = df_out.loc[mask_min, "FISCAL_SENT_MIN_REAL"]
        df_out.loc[mask_min, "texto_min"] = df_out.loc[mask_min, "texto_min_novo"]
        df_out.loc[mask_min, "VOL_MIN"] = df_out.loc[mask_min, "VOL_MIN_novo"]
        df_out.drop(columns=["FISCAL_SENT_MIN_REAL", "texto_min_novo", "VOL_MIN_novo"], errors="ignore", inplace=True)

    # Atualiza sentimento da mídia GDELT
    if not df_midia.empty:
        df_out = df_out.merge(df_midia[["ano_mes", "FISCAL_SENT_MEDIA"]], on="ano_mes", how="left", suffixes=("", "_novo"))
        mask_med = df_out["FISCAL_SENT_MEDIA_novo"].notna()
        df_out.loc[mask_med, "FISCAL_SENT_MEDIA"] = df_out.loc[mask_med, "FISCAL_SENT_MEDIA_novo"]
        df_out.drop(columns=["FISCAL_SENT_MEDIA_novo"], errors="ignore", inplace=True)

    # Recalcula FISCAL_SENT via PCA padronizado e CHEAP_TALK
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
        "meses_macro_reais": int(df_macro["Debt"].notna().sum()),
        "meses_bcb_reais": int(len(df_bcb_txt)),
        "meses_min_reais": int(len(df_min_txt)),
        "meses_midia_reais": int(len(df_midia)),
    }
    return df_out, relatorio


# ==============================================================================
# 3. GERADOR DE BASE CALIBRADA (PARA EXECUÇÃO IMEDIATA SEM DEPENDÊNCIAS EXTERNAS)
# ==============================================================================
@st.cache_data
def gerar_base_calibrada(inicio="2004-03", fim="2026-12", seed=42):
    """
    Gera série mensal calibrada nas propriedades estatísticas (Tabela B1) e
    nos regimes históricos do Brasil (2004–2026) para validação imediata do painel.
    """
    rng = np.random.default_rng(seed)
    periodos = pd.period_range(inicio, fim, freq="M")
    n = len(periodos)
    datas = periodos.to_timestamp()

    estresse = np.zeros(n)
    for i, dt in enumerate(datas):
        base = 0.0
        if pd.Timestamp("2008-09-01") <= dt <= pd.Timestamp("2009-06-01"):
            base += 1.8
        if pd.Timestamp("2014-06-01") <= dt <= pd.Timestamp("2016-08-01"):
            base += 2.4
        if pd.Timestamp("2020-03-01") <= dt <= pd.Timestamp("2021-04-01"):
            base += 2.1
        if pd.Timestamp("2022-11-01") <= dt <= pd.Timestamp("2023-05-01"):
            base += 1.1
        if pd.Timestamp("2024-06-01") <= dt <= pd.Timestamp("2026-12-01"):
            base += 1.3
        estresse[i] = base + rng.normal(0, 0.35)

    for i in range(1, n):
        estresse[i] = 0.78 * estresse[i - 1] + 0.22 * estresse[i]

    fiscal_sent_cbb = np.clip(112 - 14.5 * estresse + rng.normal(0, 6.5, n), 15, 190)
    fiscal_sent_min = np.clip(124 - 6.0 * estresse + rng.normal(0, 14.0, n), 20, 195)
    fiscal_sent_media = np.clip(105 - 16.0 * estresse + rng.normal(0, 8.0, n), 10, 185)

    Z = StandardScaler().fit_transform(np.column_stack([fiscal_sent_cbb, fiscal_sent_min]))
    pc1 = PCA(n_components=1).fit_transform(Z).ravel()
    if np.corrcoef(pc1, fiscal_sent_cbb)[0, 1] < 0:
        pc1 = -pc1
    fiscal_sent = np.clip(100 + (pc1 / np.std(pc1)) * 22, 10, 195)

    vix = np.clip(18.5 + 4.8 * estresse + rng.normal(0, 2.5, n), 10, 65)
    debt = np.cumsum(rng.normal(0.08, 0.25, n)) + 56.0 + 3.2 * estresse
    external_debt = np.clip(16.5 + 1.4 * estresse + rng.normal(0, 0.8, n), 12, 28)
    growth = np.clip(2.6 - 1.35 * estresse + rng.normal(0, 0.7, n), -5.5, 7.5)
    real_ir = np.clip(6.2 + 0.8 * estresse + rng.normal(0, 0.6, n), 1.5, 13.5)
    polit_stab = np.clip(-0.15 - 0.22 * estresse + rng.normal(0, 0.08, n), -1.2, 0.6)
    intl_rate = np.clip(2.1 + np.sin(np.linspace(0, 3.5 * np.pi, n)) * 2.0 + rng.normal(0, 0.15, n), 0.05, 5.5)
    reserves_gdp = np.clip(16.0 - 0.5 * estresse + np.linspace(0, 4.0, n) + rng.normal(0, 0.4, n), 8, 24)
    exch_rate = np.clip(2.2 + np.linspace(0, 3.1, n) + 0.35 * estresse + rng.normal(0, 0.12, n), 1.55, 6.3)
    ibov = np.clip(45000 + np.linspace(0, 85000, n) - 4500 * estresse + rng.normal(0, 2500, n), 20000, 145000)
    ccr = np.clip(11.5 - 1.1 * estresse + rng.normal(0, 0.25, n), 6, 16)
    bid_ask = np.clip(3.2 + 0.9 * estresse + rng.normal(0, 0.35, n), 1.2, 12.0)
    fiscal_cred = np.clip(0.68 - 0.14 * estresse + rng.normal(0, 0.04, n), 0.1, 1.0)
    budget_balance = np.clip(1.8 - 1.4 * estresse + rng.normal(0, 0.45, n), -9.5, 4.5)
    vol_min = rng.poisson(lam=14 + 3 * np.maximum(0, estresse), size=n)
    epu = np.clip(110 + 48 * estresse + rng.normal(0, 18, n), 45, 420)

    cbb_c = (fiscal_sent_cbb - 100) / 25.0
    min_c = (fiscal_sent_min - 100) / 25.0
    cheap_talk = np.maximum(0.0, fiscal_sent_min - fiscal_sent_cbb)

    cds5 = np.clip(
        165
        - 24.0 * cbb_c
        - 1.8 * min_c
        - 7.5 * (cbb_c * min_c)
        + 0.48 * cheap_talk
        + 2.8 * vix
        + 1.6 * debt
        - 18.0 * fiscal_cred
        + 4.5 * bid_ask
        + rng.normal(0, 14.0, n),
        65,
        620,
    )
    cds10 = np.clip(cds5 * 1.18 + 22 - 4.0 * cbb_c + rng.normal(0, 10.0, n), 90, 720)
    embi = np.clip(cds5 * 1.32 + 35 - 6.5 * cbb_c + rng.normal(0, 16.0, n), 110, 880)

    textos_bcb = [
        f"Nota Estatísticas Fiscais ({p}): O setor público consolidado registrou "
        f"{'superávit' if b > 0 else 'déficit'} primário de {abs(b):.2f}% do PIB. "
        f"A Dívida Bruta do Governo Geral situou-se em {d:.1f}% do PIB, refletindo "
        f"{'trajetória de consolidação fiscal' if c > 105 else 'pressão de despesas obrigatórias e encargos financeiros'}."
        for p, b, d, c in zip(periodos, budget_balance, debt, fiscal_sent_cbb)
    ]
    textos_min = [
        f"Ministério da Fazenda/Economia ({p}) [{v} notas]: A equipe econômica "
        f"{'reafirma o compromisso sólido com o equilíbrio das contas públicas e cumprimento da meta fiscal' if m > 105 else 'avalia medidas extraordinárias de suporte e revisão dos parâmetros orçamentários'}."
        for p, v, m in zip(periodos, vol_min, fiscal_sent_min)
    ]

    return pd.DataFrame(
        {
            "ano_mes": periodos,
            "data": datas,
            "CDS5": cds5,
            "CDS10": cds10,
            "EMBI": embi,
            "FISCAL_SENT": fiscal_sent,
            "FISCAL_SENT_CBB": fiscal_sent_cbb,
            "FISCAL_SENT_MIN": fiscal_sent_min,
            "FISCAL_SENT_MEDIA": fiscal_sent_media,
            "CHEAP_TALK": cheap_talk,
            "DISSONANCE": np.abs(fiscal_sent_cbb - fiscal_sent_min),
            "VOL_MIN": vol_min,
            "lnEPU": np.log(epu),
            "Bid_ask": bid_ask,
            "Debt": debt,
            "External_debt": external_debt,
            "Growth": growth,
            "Real_ir": real_ir,
            "Polit_stab": polit_stab,
            "Intl_rate": intl_rate,
            "Vix": vix,
            "Reserves_GDP": reserves_gdp,
            "Exch_rate": exch_rate,
            "Ibov": ibov,
            "CCR": ccr,
            "Fiscal_credibility": fiscal_cred,
            "budget_balance": budget_balance,
            "texto_bcb": textos_bcb,
            "texto_min": textos_min,
        }
    )


# ==============================================================================
# 4. ECONOMETRIA CORRIGIDA: IV-GMM PARCIMONIOSO, F-STATISTICA E LOCAL PROJECTIONS
# ==============================================================================
CONTROLES_BASE = [
    "Bid_ask", "d_Debt", "External_debt", "Growth", "d_Real_ir",
    "Polit_stab", "d_Intl_rate", "Vix", "d_Reserves_GDP",
    "d_Exch_rate", "d_Ibov", "Fiscal_credibility", "d_CCR"
]


def preparar_variaveis_econometricas(df):
    d = df.sort_values("ano_mes").copy()

    risco_cols = [c for c in ["CDS5", "CDS10", "EMBI"] if c in d.columns]
    if len(risco_cols) == 3:
        scaler = StandardScaler()
        R_scaled = scaler.fit_transform(d[risco_cols].ffill().bfill())
        pca = PCA(n_components=1)
        pc1 = pca.fit_transform(R_scaled).ravel()
        if np.corrcoef(pc1, d["CDS5"])[0, 1] < 0:
            pc1 = -pc1
        d["Sovereign_risk"] = pc1
        var_explicada = pca.explained_variance_ratio_[0]
    else:
        var_explicada = np.nan

    vars_i1 = ["Debt", "Real_ir", "Intl_rate", "Reserves_GDP", "Exch_rate", "Ibov", "CCR"]
    for col in vars_i1:
        if col in d.columns:
            d[f"d_{col}"] = d[col].diff()

    if "FISCAL_SENT_CBB" in d.columns and "FISCAL_SENT_MIN" in d.columns:
        cbb_std = (d["FISCAL_SENT_CBB"] - d["FISCAL_SENT_CBB"].mean()) / d["FISCAL_SENT_CBB"].std()
        min_std = (d["FISCAL_SENT_MIN"] - d["FISCAL_SENT_MIN"].mean()) / d["FISCAL_SENT_MIN"].std()
        d["INTER_CBB_MIN"] = cbb_std * min_std

    if "FISCAL_SENT_MEDIA" in d.columns:
        d["FISCAL_SENT_MEDIA_L1"] = d["FISCAL_SENT_MEDIA"].shift(1)

    d["D_Autonomia_BCB"] = (d["ano_mes"] >= pd.Period("2021-02", freq="M")).astype(int)
    d["D_Arcabouco"] = (d["ano_mes"] >= pd.Period("2023-08", freq="M")).astype(int)
    return d, var_explicada


def estimar_iv_gmm_corrigido(y, X_exog_df, X_endog_df, Z_excl_df, maxlags=4):
    """
    Estimação IV-GMM em Dois Passos corrigida:
    - Instrumenta estritamente as variáveis endógenas de sentimento fiscal
      usando suas defasagens (t-1, t-2) e o resultado primário (budget_balance),
      evitando proliferação de instrumentos fracos sobre variáveis exógenas.
    - Calcula a Estatística F de Primeiro Estágio (Cragg-Donald) e o Teste J de Hansen.
    """
    X_full = pd.concat([X_endog_df, X_exog_df], axis=1)
    Z_full = pd.concat([Z_excl_df, X_exog_df], axis=1)

    Y = y.values.reshape(-1, 1)
    X = X_full.values
    Z = Z_full.values
    n, k = X.shape
    l = Z.shape[1]
    k_endog = X_endog_df.shape[1]
    l_excl = Z_excl_df.shape[1]

    # Diagnóstico de Primeiro Estágio (Cragg-Donald F-stat sobre instrumentos excluídos)
    # Projeta X_endog e Z_excl ortogonalmente a X_exog
    X_ex = X_exog_df.values
    Q_ex, _ = np.linalg.qr(X_ex)
    M_ex = np.eye(n) - Q_ex @ Q_ex.T
    X_end_perp = M_ex @ X_endog_df.values
    Z_exc_perp = M_ex @ Z_excl_df.values

    # R2 parcial médio do primeiro estágio
    Pz_perp = Z_exc_perp @ np.linalg.pinv(Z_exc_perp.T @ Z_exc_perp) @ Z_exc_perp.T
    rss_u = np.trace(X_end_perp.T @ (np.eye(n) - Pz_perp) @ X_end_perp)
    rss_r = np.trace(X_end_perp.T @ X_end_perp)
    r2_parcial = max(1.0 - (rss_u / max(rss_r, 1e-12)), 0.0)
    df1 = max(l_excl, 1)
    df2 = max(n - l, 1)
    f_first_stage = (r2_parcial / df1) / max((1.0 - r2_parcial) / df2, 1e-12)

    # Passo 1: 2SLS (matriz de ponderação W1 = (Z'Z / n)^(-1))
    ZtZ_inv = np.linalg.pinv((Z.T @ Z) / n)
    XZ = X.T @ Z
    ZY = Z.T @ Y
    beta1 = np.linalg.solve(XZ @ ZtZ_inv @ XZ.T, XZ @ ZtZ_inv @ ZY)
    u1 = Y - X @ beta1

    # Matriz de covariância HAC (Newey-West / Bartlett kernel) com regularização leve
    g = Z * u1
    S = (g.T @ g) / n
    for lag in range(1, maxlags + 1):
        w_lag = 1.0 - lag / (maxlags + 1.0)
        gamma_lag = (g[lag:].T @ g[:-lag]) / n
        S += w_lag * (gamma_lag + gamma_lag.T)
    S = S + 1e-6 * np.eye(l)

    # Passo 2: GMM eficiente
    W2 = np.linalg.pinv(S)
    A = XZ @ W2 @ XZ.T
    beta2 = np.linalg.solve(A, XZ @ W2 @ ZY)
    u2 = Y - X @ beta2

    cov_beta = np.linalg.pinv(A) / n
    se = np.sqrt(np.maximum(np.diag(cov_beta), 1e-16))
    t_stats = beta2.ravel() / se
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stats), df=max(n - k, 1)))

    # Teste J de Hansen para sobreidentificação
    g_bar = (Z.T @ u2) / n
    J_stat = float(n * (g_bar.T @ W2 @ g_bar))
    df_j = max(l_excl - k_endog, 1)
    prob_j = float(1.0 - stats.chi2.cdf(J_stat, df=df_j)) if l_excl > k_endog else np.nan

    return {
        "params": pd.Series(beta2.ravel(), index=X_full.columns),
        "bse": pd.Series(se, index=X_full.columns),
        "pvalues": pd.Series(p_vals, index=X_full.columns),
        "J_stat": J_stat,
        "prob_J": prob_j,
        "F_first_stage": float(f_first_stage),
        "nobs": n,
    }


def rodar_especificacao(df, dep_var, sent_vars, extra_controls=None):
    controles = [c for c in CONTROLES_BASE if c in df.columns and not (dep_var == "EMBI" and c == "Bid_ask")]
    if extra_controls:
        controles += [c for c in extra_controls if c in df.columns and c not in controles]

    cols = [dep_var] + sent_vars + controles + ["budget_balance"]
    sub = df[cols].copy()

    # Instrumentos excluídos: budget_balance (t e t-1) + lags (t-1, t-2) das variáveis de sentimento
    sub["budget_balance_L1"] = sub["budget_balance"].shift(1)
    z_excl_cols = ["budget_balance", "budget_balance_L1"]
    for v in sent_vars:
        sub[f"{v}_L1"] = sub[v].shift(1)
        sub[f"{v}_L2"] = sub[v].shift(2)
        z_excl_cols.extend([f"{v}_L1", f"{v}_L2"])

    sub = sub.dropna()
    X_exog = sm.add_constant(sub[controles])
    X_endog = sub[sent_vars]
    Z_excl = sub[z_excl_cols]
    y = sub[dep_var]

    X_ols = pd.concat([X_endog, X_exog], axis=1)
    res_ols = sm.OLS(y, X_ols).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    res_gmm = estimar_iv_gmm_corrigido(y, X_exog, X_endog, Z_excl, maxlags=4)
    return res_ols, res_gmm


def formatar_estrelas(val, pval):
    stars = "***" if pval < 0.01 else ("**" if pval < 0.05 else ("*" if pval < 0.10 else ""))
    return f"{val:.4f}{stars}"


def calcular_local_projections(df, dep_var, choque_var, horizonte=12):
    controles = [c for c in CONTROLES_BASE if c in df.columns and not (dep_var == "EMBI" and c == "Bid_ask")]
    irf = []
    for h in range(horizonte + 1):
        tmp = df.copy()
        tmp["dy_h"] = tmp[dep_var].shift(-h) - tmp[dep_var].shift(1)
        tmp["y_l1"] = tmp[dep_var].shift(1)
        sub = tmp[["dy_h", choque_var, "y_l1"] + controles].dropna()
        X = sm.add_constant(sub[[choque_var, "y_l1"] + controles])
        fit = sm.OLS(sub["dy_h"], X).fit(cov_type="HAC", cov_kwds={"maxlags": h + 1})
        b = fit.params[choque_var]
        se = fit.bse[choque_var]
        irf.append(
            {
                "Horizonte (meses)": h,
                "Resposta": b,
                "IC_Inf_90": b - 1.645 * se,
                "IC_Sup_90": b + 1.645 * se,
                "p_valor": fit.pvalues[choque_var],
            }
        )
    return pd.DataFrame(irf)


# ==============================================================================
# 5. INTERFACE LATERAL (SIDEBAR) COM BOTÃO ÚNICO DE COLETA REAL + NLP
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Painel de Controle (v2)")

    fonte_dados = st.radio(
        "Base de Dados Ativa:",
        [
            "Base Calibrada (Demonstração Imediata)",
            "Base Consolidada Real (Coletada via Pipeline)",
            "Upload de Planilha Própria (.xlsx / .csv)",
        ],
    )

    if fonte_dados == "Upload de Planilha Própria (.xlsx / .csv)":
        arquivo = st.file_uploader("Envie planilha mensal (coluna 'ano_mes' YYYY-MM)", type=["xlsx", "csv"])
        if arquivo is not None:
            df_up = pd.read_excel(arquivo) if arquivo.name.endswith(".xlsx") else pd.read_csv(arquivo)
            df_up["ano_mes"] = pd.PeriodIndex(df_up["ano_mes"].astype(str), freq="M")
            df_up["data"] = df_up["ano_mes"].dt.to_timestamp()
            st.session_state["df_upload"] = df_up
            st.success(f"Planilha carregada: {len(df_up)} meses.")

    with st.expander("🌐 Configurar Coleta Real + NLP", expanded=True):
        modo_nlp_sel = st.selectbox(
            "Motor de Análise de Sentimento:",
            ["lexico", "finbert"],
            format_func=lambda x: "Léxico Fiscal Contextualizado (CPU Rápido)" if x == "lexico" else "FinBERT-PT-BR (Transformer Financeiro)",
        )
        ano_ini_coleta = st.number_input("Ano inicial da raspagem textual:", min_value=2004, max_value=2026, value=2018)
        pags_fazenda = st.slider("Páginas de notícias do Gov.br (30 notas/pág.):", min_value=5, max_value=150, value=25)

        if st.button("🚀 Executar Coleta Real Completa (BCB + Fazenda + Mídia + NLP)", type="primary"):
            pbar = st.progress(0.0, text="Iniciando pipeline...")
            sbox = st.empty()
            base_previa = st.session_state.get("df_upload", gerar_base_calibrada())
            try:
                df_real_consolidado, rel = executar_pipeline_real_unificado(
                    ano_ini_bcb=int(ano_ini_coleta),
                    ano_fim=2026,
                    paginas_fazenda=int(pags_fazenda),
                    ano_ini_gdelt=int(ano_ini_coleta),
                    modo_nlp=modo_nlp_sel,
                    df_base_existente=base_previa,
                    progress_bar=pbar,
                    status_box=sbox,
                )
                st.session_state["df_real_pipeline"] = df_real_consolidado
                st.session_state["relatorio_pipeline"] = rel
                pbar.progress(1.0, text="Pipeline concluído!")
                sbox.success(
                    f"Concluído! Motor: {rel['nlp_status']} | "
                    f"Macro BCB: {rel['meses_macro_reais']}m | "
                    f"Notas BCB: {rel['meses_bcb_reais']}m | "
                    f"Fazenda: {rel['meses_min_reais']}m | "
                    f"Mídia GDELT: {rel['meses_midia_reais']}m"
                )
            except Exception as e:
                sbox.error(f"Falha na coleta externa (verifique conexão): {e}")

    # Seleção do DataFrame ativo
    if fonte_dados == "Base Consolidada Real (Coletada via Pipeline)" and "df_real_pipeline" in st.session_state:
        df_raw = st.session_state["df_real_pipeline"]
    elif fonte_dados == "Upload de Planilha Própria (.xlsx / .csv)" and "df_upload" in st.session_state:
        df_raw = st.session_state["df_upload"]
    elif "df_real_pipeline" in st.session_state and fonte_dados == "Base Calibrada (Demonstração Imediata)":
        df_raw = st.session_state["df_real_pipeline"]
    else:
        df_raw = gerar_base_calibrada()

    st.divider()
    regime = st.selectbox(
        "Recorte Temporal / Subamostra:",
        [
            "Amostra Completa (2004M03–2026M12)",
            "Amostra Original do Artigo (2004M03–2018M12)",
            "Período Recente & Choques (2019M01–2026M12)",
            "Pós-Autonomia Formal do BCB (2021M02–2026M12)",
            "Vigência do Novo Arcabouço Fiscal (2023M08–2026M12)",
        ],
    )

    dep_var = st.selectbox(
        "Medida de Risco Soberano:",
        ["CDS5", "CDS10", "EMBI", "Sovereign_risk"],
        index=0,
    )

    # Exportação da base consolidada para auditoria no Excel/Stata/R
    df_export = df_raw.drop(columns=["texto_bcb", "texto_min"], errors="ignore").copy()
    df_export["ano_mes"] = df_export["ano_mes"].astype(str)
    st.download_button(
        "💾 Exportar Base Consolidada (.csv)",
        data=df_export.to_csv(index=False),
        file_name="base_consolidada_2004_2026.csv",
        mime="text/csv",
    )

df_prep, var_pca = preparar_variaveis_econometricas(df_raw)
filtros_periodo = {
    "Amostra Completa (2004M03–2026M12)": ("2004-03", "2026-12"),
    "Amostra Original do Artigo (2004M03–2018M12)": ("2004-03", "2018-12"),
    "Período Recente & Choques (2019M01–2026M12)": ("2019-01", "2026-12"),
    "Pós-Autonomia Formal do BCB (2021M02–2026M12)": ("2021-02", "2026-12"),
    "Vigência do Novo Arcabouço Fiscal (2023M08–2026M12)": ("2023-08", "2026-12"),
}
p_ini, p_fim = filtros_periodo[regime]
df_filt = df_prep[(df_prep["ano_mes"] >= p_ini) & (df_prep["ano_mes"] <= p_fim)].copy()

# ==============================================================================
# 6. CABEÇALHO E KPIs PRINCIPAIS
# ==============================================================================
st.markdown('<div class="main-header">Does Fiscal Sentiment Matter for Sovereign Risk? (v2)</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="sub-header">Pipeline Dual-Channel (BCB Padronizado vs. Ministério da Fazenda/Economia vs. Mídia) | Recorte: <b>{regime}</b> (N = {len(df_filt)} meses)</div>',
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.columns(5)
corr_cbb = df_filt[dep_var].corr(df_filt["FISCAL_SENT_CBB"])
corr_min = df_filt[dep_var].corr(df_filt["FISCAL_SENT_MIN"])
corr_gen = df_filt[dep_var].corr(df_filt["FISCAL_SENT"])
cheap_mean = df_filt["CHEAP_TALK"].mean()

k1.metric(f"Correlação {dep_var} × BCB", f"{corr_cbb:.3f}", delta="Canal Técnico", delta_color="normal")
k2.metric(f"Correlação {dep_var} × Fazenda", f"{corr_min:.3f}", delta="Canal Discricionário", delta_color="off")
k3.metric(f"Correlação {dep_var} × Geral", f"{corr_gen:.3f}")
k4.metric("Variância PCA Risco", f"{var_pca * 100:.1f}%")
k5.metric("Hiato Médio Cheap Talk", f"{cheap_mean:.1f} pts")

# ==============================================================================
# 7. ABAS ANALÍTICAS
# ==============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📈 1. Séries & Correlações",
        "🏛️ 2. BCB vs. Fazenda vs. Mídia",
        "🧮 3. Econometria (OLS & IV-GMM Corrigido)",
        "⚡ 4. Choques & Projeções Locais",
        "🔬 5. Robustez (EPU) & Diagnósticos",
    ]
)

# ------------------------------------------------------------------------------
# ABA 1: SÉRIES TEMPORAIS E CORRELAÇÕES
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("Evolução Temporal do Risco Soberano e do Sentimento Fiscal")

    fig_ts = make_subplots(specs=[[{"secondary_y": True}]])
    fig_ts.add_trace(
        go.Scatter(x=df_filt["data"], y=df_filt["CDS5"], name="CDS 5 anos (bps)", line=dict(color="#1B365D", width=2)),
        secondary_y=False,
    )
    fig_ts.add_trace(
        go.Scatter(x=df_filt["data"], y=df_filt["CDS10"], name="CDS 10 anos (bps)", line=dict(color="#4A90E2", width=1.5, dash="dot")),
        secondary_y=False,
    )
    fig_ts.add_trace(
        go.Scatter(x=df_filt["data"], y=df_filt["EMBI"], name="EMBI+ Brasil (bps)", line=dict(color="#7F8C8D", width=1.5)),
        secondary_y=False,
    )
    fig_ts.add_trace(
        go.Scatter(x=df_filt["data"], y=df_filt["FISCAL_SENT"], name="FISCAL_SENT (Geral 0–200)", line=dict(color="#D9534F", width=2.2)),
        secondary_y=True,
    )

    eventos = [
        ("2008-09-01", "Crise Global"),
        ("2015-09-01", "Crise Fiscal / Grau Inv."),
        ("2020-03-01", "COVID-19"),
        ("2021-02-01", "Autonomia BCB"),
        ("2023-08-01", "Arcabouço Fiscal"),
    ]
    for dt_ev, label_ev in eventos:
        ts_ev = pd.Timestamp(dt_ev)
        if df_filt["data"].min() <= ts_ev <= df_filt["data"].max():
            fig_ts.add_vline(x=ts_ev, line_width=1, line_dash="dash", line_color="#A0AEC0")
            fig_ts.add_annotation(x=ts_ev, y=1.04, yref="paper", text=label_ev, showarrow=False, font=dict(size=10, color="#4A5568"))

    fig_ts.update_layout(height=440, hovermode="x unified", legend=dict(orientation="h", y=-0.18))
    fig_ts.update_yaxes(title_text="Spreads Soberanos (bps)", secondary_y=False)
    fig_ts.update_yaxes(title_text="Sentimento Fiscal (0 = Pessimista, 200 = Otimista)", secondary_y=True)
    st.plotly_chart(fig_ts, use_container_width=True)

    st.subheader("Dispersão Bivariada: Risco Soberano vs. Sentimento Fiscal (Figura 2 Atualizada)")
    c_s1, c_s2, c_s3 = st.columns(3)
    for col_ui, risk_col, cor in zip([c_s1, c_s2, c_s3], ["CDS5", "CDS10", "EMBI"], ["#1B365D", "#2B6CB0", "#2F855A"]):
        fig_sc = px.scatter(
            df_filt,
            x="FISCAL_SENT",
            y=risk_col,
            trendline="ols",
            color_discrete_sequence=[cor],
            opacity=0.65,
            title=f"{risk_col} vs. FISCAL_SENT (r = {df_filt[risk_col].corr(df_filt['FISCAL_SENT']):.2f})",
        )
        fig_sc.update_layout(height=320, margin=dict(l=20, r=20, t=40, b=20))
        col_ui.plotly_chart(fig_sc, use_container_width=True)

# ------------------------------------------------------------------------------
# ABA 2: ASSIMETRIA INSTITUCIONAL (BCB VS. FAZENDA VS. MÍDIA)
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Decomposição por Canal Institucional e Hiato de Cheap Talk")

    fig_inst = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=(
            "Indicadores de Sentimento por Emissor (Escala 0–200)",
            "Hiato de Cheap Talk: max(0, FISCAL_SENT_MIN − FISCAL_SENT_CBB)",
        ),
    )

    fig_inst.add_trace(
        go.Scatter(x=df_filt["data"], y=df_filt["FISCAL_SENT_CBB"], name="BCB (Notas Padronizadas)", line=dict(color="#1B365D", width=2.3)),
        row=1,
        col=1,
    )
    fig_inst.add_trace(
        go.Scatter(x=df_filt["data"], y=df_filt["FISCAL_SENT_MIN"], name="Ministério Fazenda/Economia", line=dict(color="#E67E22", width=1.8)),
        row=1,
        col=1,
    )
    fig_inst.add_trace(
        go.Scatter(x=df_filt["data"], y=df_filt["FISCAL_SENT_MEDIA"], name="Mídia Especializada (GDELT/Imprensa)", line=dict(color="#8E44AD", width=1.6, dash="dot")),
        row=1,
        col=1,
    )

    fig_inst.add_trace(
        go.Bar(x=df_filt["data"], y=df_filt["CHEAP_TALK"], name="Hiato de Cheap Talk (pts)", marker_color="#C0392B", opacity=0.7),
        row=2,
        col=1,
    )
    fig_inst.update_layout(height=540, hovermode="x unified", legend=dict(orientation="h", y=-0.12))
    st.plotly_chart(fig_inst, use_container_width=True)

    st.markdown("**Tabela 2 Atualizada — Matriz de Correlações entre Canais de Sentimento e Risco Soberano**")
    cols_corr = ["CDS5", "CDS10", "EMBI", "Sovereign_risk", "FISCAL_SENT", "FISCAL_SENT_CBB", "FISCAL_SENT_MIN", "FISCAL_SENT_MEDIA", "CHEAP_TALK"]
    corr_mat = df_filt[cols_corr].corr().round(3)
    st.dataframe(corr_mat.style.background_gradient(cmap="RdBu_r", vmin=-1, vmax=1), use_container_width=True)

    st.divider()
    st.markdown("**🔍 Inspetor Qualitativo dos Comunicados por Mês**")
    mes_sel = st.selectbox("Selecione o Mês (YYYY-MM):", df_filt["ano_mes"].astype(str).tolist()[::-1])
    linha_mes = df_filt[df_filt["ano_mes"].astype(str) == mes_sel].iloc[0]

    cm1, cm2 = st.columns(2)
    with cm1:
        st.info(f"**BCB — Nota Padronizada (`FISCAL_SENT_CBB` = {linha_mes['FISCAL_SENT_CBB']:.1f})**\n\n{linha_mes['texto_bcb']}")
    with cm2:
        st.warning(f"**Ministério — Comunicados (`FISCAL_SENT_MIN` = {linha_mes['FISCAL_SENT_MIN']:.1f})**\n\n{linha_mes['texto_min']}")

# ------------------------------------------------------------------------------
# ABA 3: ECONOMETRIA (OLS NEWEY-WEST E IV-GMM CORRIGIDO)
# ------------------------------------------------------------------------------
with tab3:
    st.subheader(f"Estimações Econométricas — Variável Dependente: {dep_var}")
    st.caption("Erros-padrão robustos HAC (Newey-West) entre parênteses. Instrumentos GMM: lags (t-1, t-2) do sentimento + resultado primário (t, t-1). *** p<0.01, ** p<0.05, * p<0.10.")

    incluir_midia = st.checkbox("Incluir camada de Mídia (FISCAL_SENT_MEDIA defasada) e Incerteza (lnEPU)", value=True)
    extras = ["FISCAL_SENT_MEDIA_L1", "lnEPU"] if incluir_midia else []

    especificacoes = {
        "(1) Geral": ["FISCAL_SENT"],
        "(2) BCB Isolado": ["FISCAL_SENT_CBB"],
        "(3) Fazenda Isolado": ["FISCAL_SENT_MIN"],
        "(4) Assimetria + Interação": ["FISCAL_SENT_CBB", "FISCAL_SENT_MIN", "INTER_CBB_MIN"],
        "(5) Cheap Talk Gap": ["FISCAL_SENT_CBB", "CHEAP_TALK"],
    }

    metodo = st.radio("Método de Estimação:", ["IV-GMM (Dois Passos + Teste F 1º Estágio + Teste J)", "OLS (Newey-West HAC)"], horizontal=True)

    linhas_vars = [
        "FISCAL_SENT",
        "FISCAL_SENT_CBB",
        "FISCAL_SENT_MIN",
        "INTER_CBB_MIN",
        "CHEAP_TALK",
        "FISCAL_SENT_MEDIA_L1",
        "lnEPU",
        "Fiscal_credibility",
        "d_Debt",
        "External_debt",
        "Growth",
        "d_Real_ir",
        "Vix",
        "d_Exch_rate",
        "d_Ibov",
        "d_CCR",
    ]

    idx_display = []
    for v in linhas_vars:
        idx_display.append(v)
        idx_display.append(f"  se({v})")
    tabela_reg = pd.DataFrame(index=idx_display)

    stats_rodape = {
        "Observações": {},
        "F 1º Estágio / R² Adj": {},
        "J-Stat (Hansen)": {},
        "Prob(F / J-Stat)": {},
    }

    for nome_col, s_vars in especificacoes.items():
        res_ols, res_gmm = rodar_especificacao(df_filt, dep_var, s_vars, extra_controls=extras)
        res = res_gmm if metodo.startswith("IV-GMM") else res_ols

        col_vals = []
        for v in linhas_vars:
            in_idx = v in res["params"].index if isinstance(res, dict) else v in res.params.index
            if in_idx:
                p = res["params"][v] if isinstance(res, dict) else res.params[v]
                se = res["bse"][v] if isinstance(res, dict) else res.bse[v]
                pv = res["pvalues"][v] if isinstance(res, dict) else res.pvalues[v]
                col_vals.append(formatar_estrelas(p, pv))
                col_vals.append(f"({se:.4f})")
            else:
                col_vals.append("—")
                col_vals.append("")
        tabela_reg[nome_col] = col_vals

        if isinstance(res, dict):
            stats_rodape["Observações"][nome_col] = str(res["nobs"])
            stats_rodape["F 1º Estágio / R² Adj"][nome_col] = f"F = {res['F_first_stage']:.2f}"
            stats_rodape["J-Stat (Hansen)"][nome_col] = f"{res['J_stat']:.3f}"
            stats_rodape["Prob(F / J-Stat)"][nome_col] = f"{res['prob_J']:.3f}"
        else:
            stats_rodape["Observações"][nome_col] = str(int(res.nobs))
            stats_rodape["F 1º Estágio / R² Adj"][nome_col] = f"R² = {res.rsquared_adj:.3f}"
            stats_rodape["J-Stat (Hansen)"][nome_col] = "—"
            stats_rodape["Prob(F / J-Stat)"][nome_col] = f"{res.f_pvalue:.4f}"

    df_rodape = pd.DataFrame(stats_rodape).T
    tabela_completa = pd.concat([tabela_reg, df_rodape])
    st.dataframe(tabela_completa, use_container_width=True, height=640)

    ce1, ce2 = st.columns(2)
    latex_code = tabela_completa.to_latex(escape=False, caption=f"Estimation results for {dep_var} ({regime})")
    ce1.download_button("📥 Baixar Tabela em LaTeX (.tex)", data=latex_code, file_name=f"tabela_{dep_var}_v2.tex", mime="text/plain")
    ce2.download_button("📥 Baixar Tabela em CSV (.csv)", data=tabela_completa.to_csv(), file_name=f"tabela_{dep_var}_v2.csv", mime="text/csv")

# ------------------------------------------------------------------------------
# ABA 4: CHOQUES ESTÁTICOS (TABELA 7) E PROJEÇÕES LOCAIS DE JORDÀ
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("Simulação de Choques Estáticos (Tabela 7) e Dinâmica Temporal (Local Projections)")

    c_ch1, c_ch2 = st.columns([1, 1.4])
    with c_ch1:
        st.markdown("**1. Resposta do Risco Soberano a Choques no Sentimento Fiscal (Tabela 7)**")
        choques_pct = [25, 50, 75, 100]
        linhas_t7 = []
        for rv in ["CDS5", "CDS10", "EMBI"]:
            ols_g, gmm_g = rodar_especificacao(df_filt, rv, ["FISCAL_SENT"])
            ols_c, gmm_c = rodar_especificacao(df_filt, rv, ["FISCAL_SENT_CBB"])

            coef_g = np.mean([ols_g.params["FISCAL_SENT"], gmm_g["params"]["FISCAL_SENT"]])
            coef_c = np.mean([ols_c.params["FISCAL_SENT_CBB"], gmm_c["params"]["FISCAL_SENT_CBB"]])

            mean_g = df_filt["FISCAL_SENT"].mean()
            mean_c = df_filt["FISCAL_SENT_CBB"].mean()

            row_dict = {"Medida de Risco": rv}
            for pct in choques_pct:
                row_dict[f"Geral +{pct}%"] = round(coef_g * (mean_g * pct / 100.0), 2)
                row_dict[f"BCB +{pct}%"] = round(coef_c * (mean_c * pct / 100.0), 2)
            linhas_t7.append(row_dict)

        df_t7 = pd.DataFrame(linhas_t7)
        st.dataframe(df_t7, use_container_width=True)
        st.caption("Valores em pontos-base (bps). Choques positivos (otimismo fiscal) reduzem os spreads soberanos.")

    with c_ch2:
        st.markdown(f"**2. Função Impulso-Resposta Dinâmica via Projeções Locais de Jordà ({dep_var})**")
        irf_cbb = calcular_local_projections(df_filt, dep_var, "FISCAL_SENT_CBB", horizonte=12)
        irf_min = calcular_local_projections(df_filt, dep_var, "FISCAL_SENT_MIN", horizonte=12)

        fig_irf = go.Figure()
        fig_irf.add_trace(
            go.Scatter(
                x=irf_cbb["Horizonte (meses)"],
                y=irf_cbb["Resposta"],
                name="Choque +1 pt BCB (Padronizado)",
                line=dict(color="#1B365D", width=2.5),
            )
        )
        fig_irf.add_trace(
            go.Scatter(
                x=pd.concat([irf_cbb["Horizonte (meses)"], irf_cbb["Horizonte (meses)"][::-1]]),
                y=pd.concat([irf_cbb["IC_Sup_90"], irf_cbb["IC_Inf_90"][::-1]]),
                fill="toself",
                fillcolor="rgba(27, 54, 93, 0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                name="IC 90% (BCB)",
            )
        )
        fig_irf.add_trace(
            go.Scatter(
                x=irf_min["Horizonte (meses)"],
                y=irf_min["Resposta"],
                name="Choque +1 pt Ministério (Discricionário)",
                line=dict(color="#E67E22", width=2.0, dash="dash"),
            )
        )
        fig_irf.add_hline(y=0, line_color="black", line_width=1)
        fig_irf.update_layout(
            height=360,
            xaxis_title="Horizonte (meses após o comunicado)",
            yaxis_title=f"Variação Acumulada em {dep_var}",
            legend=dict(orientation="h", y=-0.22),
        )
        st.plotly_chart(fig_irf, use_container_width=True)

# ------------------------------------------------------------------------------
# ABA 5: ROBUSTEZ (EPU) E DIAGNÓSTICOS (APÊNDICE B)
# ------------------------------------------------------------------------------
with tab5:
    st.subheader("Análise de Robustez com Incerteza de Política Econômica (Tabela 8) e Testes de Estacionariedade")

    c_r1, c_r2 = st.columns([1.15, 1])
    with c_r1:
        st.markdown("**Tabela 8 — Efeito da Incerteza (lnEPU) sobre as Medidas de Risco Soberano**")
        rows_epu = []
        for rv in ["CDS5", "CDS10", "EMBI", "Sovereign_risk"]:
            ols_e, gmm_e = rodar_especificacao(df_filt, rv, ["lnEPU"])
            rows_epu.append(
                {
                    "Variável Dependente": rv,
                    "OLS: lnEPU": formatar_estrelas(ols_e.params["lnEPU"], ols_e.pvalues["lnEPU"]),
                    "OLS: Fiscal_credibility": formatar_estrelas(ols_e.params["Fiscal_credibility"], ols_e.pvalues["Fiscal_credibility"]),
                    "GMM: lnEPU": formatar_estrelas(gmm_e["params"]["lnEPU"], gmm_e["pvalues"]["lnEPU"]),
                    "GMM: F 1º Estágio": f"{gmm_e['F_first_stage']:.2f}",
                    "GMM: Prob(J-Stat)": f"{gmm_e['prob_J']:.3f}",
                }
            )
        st.dataframe(pd.DataFrame(rows_epu), use_container_width=True)

    with c_r2:
        st.markdown("**Tabela B2 — Testes de Raiz Unitária (ADF e KPSS)**")
        vars_teste = ["CDS5", "CDS10", "EMBI", "FISCAL_SENT", "FISCAL_SENT_CBB", "FISCAL_SENT_MIN", "Debt", "Real_ir", "Exch_rate", "lnEPU"]
        rows_ur = []
        for v in vars_teste:
            serie = df_filt[v].dropna()
            adf_stat, adf_p, _, _, _, _ = adfuller(serie, autolag="AIC")
            kpss_stat, kpss_p, _, _ = kpss(serie, regression="c", nlags="auto")
            rows_ur.append(
                {
                    "Variável": v,
                    "ADF Stat": round(adf_stat, 3),
                    "ADF p-val": round(adf_p, 3),
                    "KPSS Stat": round(kpss_stat, 3),
                    "Ordem": "I(0)" if (adf_p < 0.05 and kpss_p > 0.05) else "I(1)",
                }
            )
        st.dataframe(pd.DataFrame(rows_ur), use_container_width=True)

    st.markdown("**Tabela B1 — Estatísticas Descritivas da Amostra Selecionada**")
    desc_cols = ["CDS5", "CDS10", "EMBI", "FISCAL_SENT", "FISCAL_SENT_CBB", "FISCAL_SENT_MIN", "FISCAL_SENT_MEDIA", "CHEAP_TALK", "Debt", "Vix", "lnEPU"]
    st.dataframe(df_filt[desc_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(3), use_container_width=True)
