import os
from dotenv import load_dotenv
load_dotenv()
import streamlit as st
import pandas as pd
import plotly.express as px
from openai import OpenAI

# ── Constants ─────────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "investcorp_dummy_rates.csv")
MODEL = "gpt-4o"

RATE_COLS = ["rate_1m", "rate_2m", "rate_3m", "rate_6m", "rate_12m"]
TENOR_LABELS = {"rate_1m": "1M", "rate_2m": "2M", "rate_3m": "3M", "rate_6m": "6M", "rate_12m": "12M"}
TENOR_ORDER = ["1M", "2M", "3M", "6M", "12M"]

SYSTEM_PROMPT = """You are a data analysis assistant for an Investcorp FX rates dataset.

The dataset contains the following columns:
- source: name of the bank that submitted the quote
- ticket_size: deal size in base currency (e.g. 1000000, 5000000, 40000000)
- rate_1m: 1-month interest rate (%)
- rate_2m: 2-month interest rate (%)
- rate_3m: 3-month interest rate (%)
- rate_6m: 6-month interest rate (%)
- rate_12m: 12-month interest rate (%)
- currency: 3-letter ISO code — USD, EUR, or GBP
- date_sent_investcorp: datetime the quote request was sent
- date_replied_external: datetime the bank replied

Available banks: Morgan Stanley, Goldman Sachs, HSBC, Barclays, Bank of America, Citi, JPMorgan, Deutsche Bank

Rules:
- When the user asks to visualise, compare, or analyse rates, call generate_plot.
- For "best rates" always use aggregation = "min" (lower rate = better for the buyer).
- If the user does not specify tenors, include all five rate columns.
- For comparing rates across tenors for multiple banks/currencies, use chart_type="line" with x_axis="tenor".
- For comparing a single rate across banks or currencies, use chart_type="bar".
- For distribution / spread analysis use chart_type="box".
- For evolution over time use chart_type="time_series".
- For a bank × currency overview use chart_type="heatmap".
- After the tool call, give a brief (1–2 sentence) insight about the chart.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
        "name": "generate_plot",
        "description": "Generate a Plotly chart from the FX rates dataset.",
        "parameters": {
            "type": "object",
            "properties": {
                "chart_type": {
                    "type": "string",
                    "enum": ["bar", "line", "box", "scatter", "time_series", "heatmap"],
                    "description": (
                        "bar: category comparison; "
                        "line: rates across tenors (yield curve style) — use x_axis='tenor'; "
                        "box: distribution of rates; "
                        "scatter: correlation between two tenors; "
                        "time_series: rates over calendar time; "
                        "heatmap: bank × currency matrix"
                    ),
                },
                "tenors": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["rate_1m", "rate_2m", "rate_3m", "rate_6m", "rate_12m"],
                    },
                    "description": "Rate tenors to include. Use all five if the user does not specify.",
                },
                "group_by": {
                    "type": "string",
                    "enum": ["source", "currency"],
                    "description": "Dimension used to colour/group series.",
                },
                "x_axis": {
                    "type": "string",
                    "enum": ["source", "currency", "tenor"],
                    "description": "X-axis dimension. Use 'tenor' for yield-curve style plots.",
                },
                "filter_banks": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Restrict to these banks (exact names). Omit to include all.",
                },
                "filter_currencies": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Restrict to these currencies: USD, EUR, GBP. Omit for all.",
                },
                "filter_ticket_size_min": {
                    "type": "integer",
                    "description": "Minimum ticket size (inclusive).",
                },
                "filter_ticket_size_max": {
                    "type": "integer",
                    "description": "Maximum ticket size (inclusive).",
                },
                "aggregation": {
                    "type": "string",
                    "enum": ["min", "max", "mean", "median"],
                    "description": "Aggregation function. Use 'min' for best-rate queries.",
                },
                "title": {
                    "type": "string",
                    "description": "Descriptive chart title.",
                },
                "explanation": {
                    "type": "string",
                    "description": "1–2 sentence plain-English summary of what the chart shows.",
                },
            },
            "required": ["chart_type", "tenors", "aggregation", "title", "explanation"],
        },
        }
    }
]


# ── Data loading ───────────────────────────────────────────────────────────────
@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df.columns = [
        "source", "ticket_size",
        "rate_1m", "rate_2m", "rate_3m", "rate_6m", "rate_12m",
        "currency", "date_sent_investcorp", "date_replied_external",
    ]
    df["date_sent_investcorp"] = pd.to_datetime(df["date_sent_investcorp"])
    df["date_replied_external"] = pd.to_datetime(df["date_replied_external"])
    return df


# ── Filtering ─────────────────────────────────────────────────────────────────
def apply_filters(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    out = df.copy()
    if params.get("filter_banks"):
        out = out[out["source"].isin(params["filter_banks"])]
    if params.get("filter_currencies"):
        out = out[out["currency"].isin(params["filter_currencies"])]
    if params.get("filter_ticket_size_min") is not None:
        out = out[out["ticket_size"] >= params["filter_ticket_size_min"]]
    if params.get("filter_ticket_size_max") is not None:
        out = out[out["ticket_size"] <= params["filter_ticket_size_max"]]
    return out


# ── Plot builder ──────────────────────────────────────────────────────────────
def build_plot(df: pd.DataFrame, params: dict):
    chart_type = params.get("chart_type", "bar")
    tenors = params.get("tenors") or RATE_COLS
    group_by = params.get("group_by", "source")
    x_axis = params.get("x_axis", "source")
    agg = params.get("aggregation", "mean")
    title = params.get("title", "Rate Analysis")

    filtered = apply_filters(df, params)
    if filtered.empty:
        return None

    # ── Yield-curve / tenor comparison (line with x=tenor) ────────────────────
    if x_axis == "tenor" or (chart_type == "line" and x_axis == "tenor"):
        agg_df = filtered.groupby(group_by)[tenors].agg(agg).reset_index()
        melted = agg_df.melt(id_vars=[group_by], value_vars=tenors,
                             var_name="tenor_col", value_name="rate")
        melted["Tenor"] = melted["tenor_col"].map(TENOR_LABELS)
        fig = px.line(
            melted, x="Tenor", y="rate", color=group_by,
            title=title, markers=True,
            category_orders={"Tenor": TENOR_ORDER},
        )
        fig.update_yaxes(title="Rate (%)")
        fig.update_xaxes(title="Tenor")
        return fig

    # ── Time series ────────────────────────────────────────────────────────────
    if chart_type == "time_series":
        tmp = filtered.copy()
        tmp["date"] = tmp["date_sent_investcorp"].dt.date
        if len(tenors) == 1:
            agg_df = tmp.groupby(["date", group_by])[tenors[0]].agg(agg).reset_index()
            fig = px.line(agg_df, x="date", y=tenors[0], color=group_by,
                          title=title, markers=True)
            fig.update_yaxes(title=f"Rate (%) — {TENOR_LABELS[tenors[0]]}")
        else:
            agg_df = tmp.groupby("date")[tenors].agg(agg).reset_index()
            melted = agg_df.melt(id_vars="date", value_vars=tenors,
                                 var_name="tenor_col", value_name="rate")
            melted["Tenor"] = melted["tenor_col"].map(TENOR_LABELS)
            fig = px.line(melted, x="date", y="rate", color="Tenor",
                          title=title, markers=True,
                          category_orders={"Tenor": TENOR_ORDER})
            fig.update_yaxes(title="Rate (%)")
        fig.update_xaxes(title="Date")
        return fig

    # ── Bar chart ─────────────────────────────────────────────────────────────
    if chart_type == "bar":
        if len(tenors) == 1:
            agg_df = filtered.groupby(x_axis)[tenors[0]].agg(agg).reset_index()
            fig = px.bar(agg_df, x=x_axis, y=tenors[0], color=x_axis, title=title)
            fig.update_yaxes(title=f"Rate (%) — {TENOR_LABELS[tenors[0]]}")
        else:
            agg_df = filtered.groupby(x_axis)[tenors].agg(agg).reset_index()
            melted = agg_df.melt(id_vars=x_axis, value_vars=tenors,
                                 var_name="tenor_col", value_name="rate")
            melted["Tenor"] = melted["tenor_col"].map(TENOR_LABELS)
            fig = px.bar(melted, x=x_axis, y="rate", color="Tenor",
                         barmode="group", title=title,
                         category_orders={"Tenor": TENOR_ORDER})
            fig.update_yaxes(title="Rate (%)")
        return fig

    # ── Box plot ──────────────────────────────────────────────────────────────
    if chart_type == "box":
        if len(tenors) == 1:
            fig = px.box(filtered, x=x_axis, y=tenors[0], color=x_axis, title=title)
            fig.update_yaxes(title=f"Rate (%) — {TENOR_LABELS[tenors[0]]}")
        else:
            melted = filtered.melt(
                id_vars=[c for c in ["source", "currency", "ticket_size"] if c in filtered.columns],
                value_vars=tenors, var_name="tenor_col", value_name="rate",
            )
            melted["Tenor"] = melted["tenor_col"].map(TENOR_LABELS)
            fig = px.box(melted, x=x_axis, y="rate", color="Tenor", title=title,
                         category_orders={"Tenor": TENOR_ORDER})
            fig.update_yaxes(title="Rate (%)")
        return fig

    # ── Scatter ───────────────────────────────────────────────────────────────
    if chart_type == "scatter":
        if len(tenors) >= 2:
            fig = px.scatter(
                filtered, x=tenors[0], y=tenors[1], color=group_by,
                size="ticket_size", title=title,
                hover_data=["source", "currency", "ticket_size"],
                labels={
                    tenors[0]: f"{TENOR_LABELS[tenors[0]]} Rate (%)",
                    tenors[1]: f"{TENOR_LABELS[tenors[1]]} Rate (%)",
                },
            )
        else:
            fig = px.scatter(filtered, x="ticket_size", y=tenors[0], color=group_by,
                             title=title, hover_data=["source", "currency"])
            fig.update_yaxes(title=f"Rate (%) — {TENOR_LABELS[tenors[0]]}")
        return fig

    # ── Heatmap ───────────────────────────────────────────────────────────────
    if chart_type == "heatmap":
        tenor = tenors[0] if tenors else "rate_3m"
        pivot = filtered.pivot_table(
            values=tenor, index="source", columns="currency", aggfunc=agg
        )
        fig = px.imshow(
            pivot, title=title, color_continuous_scale="RdYlGn_r",
            labels={"color": f"Rate (%) — {TENOR_LABELS.get(tenor, tenor)}"},
        )
        return fig

    return None


# ── OpenAI API call ────────────────────────────────────────────────────────────
def call_openai(api_messages: list) -> object:
    client = OpenAI()
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + api_messages
    return client.chat.completions.create(
        model=MODEL,
        max_tokens=1024,
        tools=TOOLS,
        tool_choice="auto",
        messages=messages,
    )


def process_turn(user_text: str, df: pd.DataFrame, api_history: list):
    """
    Send a user message, handle any tool calls, and return:
      (figures_with_explanations, assistant_text, updated api_history)
    """
    import json

    api_history.append({"role": "user", "content": user_text})

    response = call_openai(api_history)
    msg = response.choices[0].message

    # Store assistant message (including any tool_calls) in history
    api_history.append(msg.model_dump(exclude_unset=False))

    figures = []   # list of (fig, explanation)
    texts = []     # text blocks

    if msg.content:
        texts.append(msg.content)

    tool_calls = msg.tool_calls or []
    for tc in tool_calls:
        if tc.function.name == "generate_plot":
            params = json.loads(tc.function.arguments)
            fig = build_plot(df, params)
            explanation = params.get("explanation", "")
            if fig is not None:
                figures.append((fig, explanation))
            api_history.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": "Plot generated successfully." if fig else "No data matched the filters.",
            })

    # If tool was called, get follow-up narrative
    if tool_calls:
        followup = call_openai(api_history)
        followup_msg = followup.choices[0].message
        api_history.append(followup_msg.model_dump(exclude_unset=False))
        if followup_msg.content:
            texts.append(followup_msg.content)

    return figures, texts, api_history


# ── Streamlit UI ──────────────────────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="Investcorp Rate Assistant",
        page_icon="📊",
        layout="wide",
    )
    st.title("📊 Investcorp Rate Analysis Assistant")
    st.caption("Ask questions in plain English — I'll turn them into charts.")

    df = load_data()

    # Sidebar ─────────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("Dataset")
        col1, col2 = st.columns(2)
        col1.metric("Quotes", len(df))
        col2.metric("Banks", df["source"].nunique())
        st.write("**Banks:** " + ", ".join(sorted(df["source"].unique())))
        st.write("**Currencies:** " + ", ".join(sorted(df["currency"].unique())))
        st.write(
            f"**Dates:** {df['date_sent_investcorp'].min().date()} → "
            f"{df['date_sent_investcorp'].max().date()}"
        )
        st.divider()
        st.subheader("Example queries")
        examples = [
            "Show best USD rates by bank across all tenors",
            "Compare EUR rates from Goldman Sachs and JPMorgan",
            "Plot the distribution of 3M GBP rates by bank",
            "How have 6M USD rates evolved over time?",
            "Show a heatmap of average 12M rates by bank and currency",
            "Which bank offers the best 3M rate for tickets over 10M?",
        ]
        for ex in examples:
            st.markdown(f"- *{ex}*")
        st.divider()
        if st.button("🗑 Clear chat"):
            st.session_state.display_msgs = []
            st.session_state.api_history = []
            st.rerun()

    # Session state ────────────────────────────────────────────────────────────
    if "display_msgs" not in st.session_state:
        st.session_state.display_msgs = []
    if "api_history" not in st.session_state:
        st.session_state.api_history = []

    # Render history ───────────────────────────────────────────────────────────
    for msg in st.session_state.display_msgs:
        with st.chat_message(msg["role"]):
            if msg.get("kind") == "plot":
                st.plotly_chart(msg["figure"], use_container_width=True)
                if msg.get("content"):
                    st.write(msg["content"])
            else:
                st.write(msg["content"])

    # Input ────────────────────────────────────────────────────────────────────
    if prompt := st.chat_input("Ask about the rates data…"):
        # Show user bubble immediately
        st.session_state.display_msgs.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                figures, texts, st.session_state.api_history = process_turn(
                    prompt, df, st.session_state.api_history
                )

            # Render charts
            for fig, explanation in figures:
                st.plotly_chart(fig, use_container_width=True)
                st.session_state.display_msgs.append({
                    "role": "assistant",
                    "kind": "plot",
                    "figure": fig,
                    "content": explanation,
                })

            # Render narrative text
            narrative = "\n\n".join(t for t in texts if t.strip())
            if narrative:
                st.write(narrative)
                st.session_state.display_msgs.append({
                    "role": "assistant",
                    "content": narrative,
                })
            elif not figures:
                fallback = "I couldn't generate a chart for that query. Could you rephrase?"
                st.write(fallback)
                st.session_state.display_msgs.append({
                    "role": "assistant",
                    "content": fallback,
                })


if __name__ == "__main__":
    main()
