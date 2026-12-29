"""View exported experiment reports with Streamlit."""
import json
from pathlib import Path
import streamlit as st

st.set_page_config(page_title="AI Evaluation Pipeline", layout="wide")
st.title("AI Evaluation Pipeline")
st.caption("Local experiment results")
folder = Path(st.sidebar.text_input("Report folder", "reports"))
files = sorted(folder.glob("v*.json")) if folder.is_dir() else []
if not files:
    st.info("Run ai-eval --compare to generate reports, then refresh this page.")
    st.stop()

selected = st.selectbox("Experiment", files, index=next((i for i, p in enumerate(files) if p.stem == "v2"), 0), format_func=lambda p: p.stem)
try:
    report = json.loads(selected.read_text(encoding="utf-8"))
    summary = report["summary"]
    rows = report["results"]
except (OSError, ValueError, KeyError) as error:
    st.error(f"Unable to read report: {error}")
    st.stop()

cols = st.columns(4)
for col, label, value in zip(cols, ["Pass rate", "Accuracy", "Faithfulness", "Latency"],
                             [f"{summary['pass_rate']:.1%}", f"{summary['mean_accuracy']:.3f}",
                              f"{summary['mean_faithfulness']:.3f}", f"{summary['mean_latency_ms']:.1f} ms"]):
    col.metric(label, value)

st.subheader("Case results")
st.dataframe([{key: row[key] for key in ("case_id", "accuracy", "relevance", "faithfulness", "passed")}
              for row in rows])
st.subheader("Lowest-scoring answers")
for row in sorted(rows, key=lambda r: (r["accuracy"], r["faithfulness"]))[:5]:
    with st.expander(f"{row['case_id']} · {row['question']}"):
        st.write("Expected", row["expected_answer"])
        st.write("Actual", row["actual_answer"])
        st.write("Reason", row["reason"])

if len(files) >= 2:
    try:
        from ai_eval.compare import comparison
        from ai_eval.models import Result
        versions = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in files}
        def read_results(version):
            return [Result(**row) for row in versions[version]["results"]]
        if "v1" in versions and "v2" in versions:
            st.subheader("Version comparison")
            st.markdown(comparison(read_results("v1"), read_results("v2")))
    except (OSError, ValueError, TypeError, KeyError) as error:
        st.warning(f"Comparison unavailable: {error}")
