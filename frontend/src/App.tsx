import ExplanationPanel from "./ExplanationPanel";
import { useEffect, useState } from "react";
import Plot from "react-plotly.js";
import ResearchDownloads from "./ResearchDownloads";

import ResearchCopilot from "./ResearchCopilot";
import { Bot as CopilotIcon } from "lucide-react";


import {
  Activity,
  BarChart3,
  FlaskConical,
  ChevronLeft,
  ChevronRight,
  RefreshCw,
} from "lucide-react";

import "./App.css";

import ContinuousECG from "./ContinuousECG";

import { API_BASE_URL as API } from "./apiConfig";

const CLASSES = ["N", "S", "V", "F"] as const;

const STAGES = ["S1", "S2", "S3", "S4"] as const;

const MODELS = [
  "logistic",
  "random_forest",
  "xgboost",
  "cnn",
] as const;

type ModelName = typeof MODELS[number];
type StageName = typeof STAGES[number];
type Page =
  | "explorer"
  | "benchmark"
  | "statistics"
  | "downloads"
  | "copilot";

const MODEL_NAMES: Record<ModelName, string> = {
  logistic: "Logistic Regression",
  random_forest: "Random Forest",
  xgboost: "XGBoost",
  cnn: "Feature-fusion CNN",
};

const MODEL_COLORS: Record<ModelName, string> = {
  logistic: "#64748b",
  random_forest: "#d97706",
  xgboost: "#2563eb",
  cnn: "#059669",
};

const CLASS_NAMES: Record<string, string> = {
  N: "Normal-type",
  S: "Supraventricular",
  V: "Ventricular",
  F: "Fusion",
};

const CLASS_COLORS: Record<string, string> = {
  N: "#059669",
  S: "#d97706",
  V: "#dc2626",
  F: "#7c3aed",
};

const STAGE_NAMES: Record<StageName, string> = {
  S1: "Waveform only",
  S2: "Waveform + RR6",
  S3: "Waveform + Context13",
  S4: "Waveform + Engineered21",
};


interface Dataset {
  heartbeats: number;
  records: number;
  sampling_frequency: number;
  class_distribution: Record<string, number>;
}

interface Recording {
  record_id: string;
  heartbeats: number;
  class_distribution: Record<string, number>;
}

interface BeatItem {
  row_index: number;
  beat_uid: string;
  reference_label: string;
}

interface BeatList {
  total: number;
  beats: BeatItem[];
}

interface Heartbeat {
  feature_names: Record<string, string[]>;
  row_index: number;
  beat_uid: string;
  record_id: string;
  reference_label: string;
  waveform: number[];
  time_seconds: number[];
  r_peak_index: number;
  features: {
    rr6: (number | null)[];
    context13: (number | null)[];
    morphology8: (number | null)[];
    engineered21: (number | null)[];
  };
}

interface Prediction {
  prediction: string;
  reference_label: string;
  correct: boolean;
  probabilities: Record<string, number>;
}

interface ModelResult {
  model: ModelName;
  stage: StageName;
  macro_f1: number;
  macro_f1_ci_low: number;
  macro_f1_ci_high: number;
  balanced_accuracy: number;
  accuracy: number;
  mcc: number;
}

interface ClassResult {
  model: ModelName;
  stage: StageName;
  class: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

interface Contrast {
  new_model: ModelName;
  new_stage: StageName;
  old_model: ModelName;
  old_stage: StageName;
  difference: number;
  ci_low: number;
  ci_high: number;
  excludes_zero: boolean;
}

interface DetailedMetrics {
  confusion_matrix: number[][];
}

interface Health {
  status: string;
  models_available: number;
}


function useResource<T>(path: string | null) {

  const [result, setResult] = useState<{
    path: string;
    data: T | null;
    error: string | null;
  } | null>(null);

  useEffect(() => {

    if (!path) return;

    const controller = new AbortController();

    fetch(`${API}${path}`, {
      signal: controller.signal,
    })
      .then(async (response) => {

        if (!response.ok) {
          throw new Error(
            `Request failed: ${response.status}`
          );
        }

        return response.json() as Promise<T>;

      })
      .then((data) => {

        setResult({
          path,
          data,
          error: null,
        });

      })
      .catch((error: unknown) => {

        if (controller.signal.aborted) return;

        setResult({
          path,
          data: null,
          error:
            error instanceof Error
              ? error.message
              : "Unable to connect to the backend.",
        });

      });

    return () => controller.abort();

  }, [path]);

  const current =
    path && result?.path === path
      ? result
      : null;

  return {
    data: current?.data ?? null,
    error: current?.error ?? null,
    loading: Boolean(path && !current),
  };
}


function formatNumber(value?: number) {
  return value == null
    ? "-"
    : value.toLocaleString();
}


function formatMetric(value?: number) {
  return value == null
    ? "-"
    : value.toFixed(4);
}


function StatCard({
  label,
  value,
  detail,
}: {
  label: string;
  value: string;
  detail: string;
}) {

  return (
    <div className="stat-card">
      <span>{label}</span>
      <strong>{value}</strong>
      <small>{detail}</small>
    </div>
  );

}


const plotConfig = {
  responsive: true,
  displaylogo: false,
  scrollZoom: true,
};


function App() {

  const [page, setPage] =
    useState<Page>("explorer");

  const [recordId, setRecordId] =
    useState("100");

  const [label, setLabel] =
    useState("");

  const [offset, setOffset] =
    useState(0);

  const [selectedRow, setSelectedRow] =
    useState<number | null>(null);

  const [model, setModel] =
    useState<ModelName>("cnn");

  const [stage, setStage] =
    useState<StageName>("S3");


  const pageSize = 50;

  const health =
    useResource<Health>("/api/health");

  const dataset =
    useResource<Dataset>("/api/dataset");

  const recordings =
    useResource<Recording[]>("/api/records");

  const summary =
    useResource<ModelResult[]>(
      "/api/research/summary"
    );

  const beatList =
    useResource<BeatList>(
      page === "explorer"
        ? `/api/records/${recordId}/beats?offset=${offset}&limit=${pageSize}${label ? `&label=${label}` : ""
        }`
        : null
    );

  const activeBeat =
    beatList.data?.beats.find(
      (beat) => beat.row_index === selectedRow
    ) ?? beatList.data?.beats[0];

  const rowIndex = activeBeat?.row_index;

  const heartbeat =
    useResource<Heartbeat>(
      page === "explorer" && rowIndex != null
        ? `/api/beats/${rowIndex}`
        : null
    );

  const prediction =
    useResource<Prediction>(
      page === "explorer" && rowIndex != null
        ? `/api/beats/${rowIndex}/predict?model=${model}&stage=${stage}`
        : null
    );

  const classMetrics =
    useResource<ClassResult[]>(
      page === "benchmark"
        ? "/api/research/class-metrics"
        : null
    );

  const detailedMetrics =
    useResource<DetailedMetrics>(
      page === "benchmark"
        ? `/api/research/metrics/${model}/${stage}`
        : null
    );

  const contrasts =
    useResource<Contrast[]>(
      page === "statistics"
        ? "/api/research/paired-contrasts"
        : null
    );

  const selectedResult =
    summary.data?.find(
      (row) =>
        row.model === model &&
        row.stage === stage
    );

  const activeClassMetrics =
    classMetrics.data?.filter(
      (row) =>
        row.model === model &&
        row.stage === stage
    ) ?? [];


 const titles = {
  explorer: "ECG Explorer",
  benchmark: "Model Benchmark",
  statistics: "Statistical Analysis",
  downloads: "Research Downloads",
  copilot: "AI Research Copilot",
};


  function resetBeats() {
    setOffset(0);
    setSelectedRow(null);
  }


  const modelControls = (

    <div className="control-grid">

      <label>
        Model

        <select
          value={model}
          onChange={(event) =>
            setModel(event.target.value as ModelName)
          }
        >
          {MODELS.map((name) => (
            <option key={name} value={name}>
              {MODEL_NAMES[name]}
            </option>
          ))}
        </select>

      </label>

      <label>
        Feature stage

        <select
          value={stage}
          onChange={(event) =>
            setStage(event.target.value as StageName)
          }
        >
          {STAGES.map((name) => (
            <option key={name} value={name}>
              {name}: {STAGE_NAMES[name]}
            </option>
          ))}
        </select>

      </label>

    </div>

  );


  return (

    <div className="app-shell">

      <aside className="sidebar">

        <div className="brand">

          <div className="brand-icon">
            <Activity size={25} />
          </div>

          <div>
            <h2>CardioNexus</h2>
            <span>ECG research platform</span>
          </div>

        </div>

        <nav>

          <button
            className={page === "explorer" ? "active" : ""}
            onClick={() => setPage("explorer")}
          >
            <Activity size={19} />
            ECG Explorer
          </button>

          <button
            className={page === "benchmark" ? "active" : ""}
            onClick={() => setPage("benchmark")}
          >
            <BarChart3 size={19} />
            Model Benchmark
          </button>

          <button
            className={page === "statistics" ? "active" : ""}
            onClick={() => setPage("statistics")}
          >
            <FlaskConical size={19} />
            Statistical Analysis
          </button>


        <button
        className={page === "downloads" ? "active" : ""}
        onClick={() => setPage("downloads")}
        >
        Research Downloads
        </button>


      <button
  className={page === "copilot" ? "active" : ""}
  onClick={() => setPage("copilot")}
>
  <CopilotIcon size={20} />
  AI Research Copilot
</button>

        </nav>

        <div className="sidebar-bottom">

          <span className="side-label">
            Evaluation dataset
          </span>

          <strong>MIT-BIH DS2</strong>

          <small>
            Benchmark held-out recordings
          </small>

          <div className="connection">

            <span
              className={`status-dot ${health.data?.status === "ready"
                  ? "connected"
                  : ""
                }`}
            />

            {health.data?.status === "ready"
              ? "Backend connected"
              : "Backend not ready"}

          </div>

          <small>Research use only</small>

        </div>

      </aside>


      <main className="main-content">

        <header className="page-header">

          <div>
            <h1>{titles[page]}</h1>
            <p>
              MIT-BIH heartbeat classification
            </p>
          </div>

          <button
            className="secondary-button"
            onClick={() => window.location.reload()}
          >
            <RefreshCw size={16} />
            Refresh
          </button>

        </header>


        {health.error && (

          <div className="error-banner">
            Cannot connect to FastAPI at {API || window.location.origin}.
            Make sure your backend server is running.
          </div>

        )}


        <section className="stats-grid">

          <StatCard
            label="Held-out heartbeats"
            value={formatNumber(dataset.data?.heartbeats)}
            detail="Benchmark test dataset"
          />

          <StatCard
            label="ECG recordings"
            value={formatNumber(dataset.data?.records)}
            detail="Held-out recordings"
          />

          <StatCard
            label="Available models"
            value={formatNumber(health.data?.models_available)}
            detail="Four families, four stages"
          />

          <StatCard
            label="Sampling frequency"
            value={dataset.data
              ? `${dataset.data.sampling_frequency} Hz`
              : "-"}
            detail="MIT-BIH ECG"
          />

        </section>


        {page === "explorer" && (

          <>

            <section className="panel">

              <h2>Recording selection</h2>

              <div className="control-grid">

                <label>
                  ECG recording

                  <select
                    value={recordId}
                    onChange={(event) => {
                      setRecordId(event.target.value);
                      resetBeats();
                    }}
                  >
                    {recordings.data?.map((record) => (

                      <option
                        key={record.record_id}
                        value={record.record_id}
                      >
                        Record {record.record_id} ·{" "}
                        {formatNumber(record.heartbeats)} beats
                      </option>

                    ))}
                  </select>

                </label>

                <label>
                  Reference heartbeat class

                  <select
                    value={label}
                    onChange={(event) => {
                      setLabel(event.target.value);
                      resetBeats();
                    }}
                  >

                    <option value="">All classes</option>

                    {CLASSES.map((name) => (

                      <option key={name} value={name}>
                        {name} · {CLASS_NAMES[name]}
                      </option>

                    ))}

                  </select>

                </label>

              </div>

              <div className="beat-navigation">

                <button
                  className="secondary-button"
                  disabled={offset === 0}
                  onClick={() => {

                    setOffset(
                      Math.max(0, offset - pageSize)
                    );

                    setSelectedRow(null);

                  }}
                >
                  <ChevronLeft size={17} />
                  Previous
                </button>

                <span>

                  {beatList.data?.total
                    ? `${offset + 1}-${Math.min(
                      offset + pageSize,
                      beatList.data.total
                    )} of ${formatNumber(
                      beatList.data.total
                    )} beats`
                    : "No heartbeats"}

                </span>

                <button
                  className="secondary-button"
                  disabled={
                    !beatList.data ||
                    offset + pageSize >= beatList.data.total
                  }
                  onClick={() => {
                    setOffset(offset + pageSize);
                    setSelectedRow(null);
                  }}
                >
                  Next
                  <ChevronRight size={17} />
                </button>

              </div>

              <label>
                Individual heartbeat

                <select
                  value={rowIndex ?? ""}
                  disabled={!beatList.data?.beats.length}
                  onChange={(event) =>
                    setSelectedRow(Number(event.target.value))
                  }
                >

                  {beatList.data?.beats.map((beat, index) => (

                    <option
                      key={beat.beat_uid}
                      value={beat.row_index}
                    >
                      Beat {offset + index + 1} ·{" "}
                      {beat.reference_label} ·{" "}
                      {beat.beat_uid}
                    </option>

                  ))}

                </select>

              </label>

              {beatList.error && (
                <p className="error-text">{beatList.error}</p>
              )}

            </section>


            <ContinuousECG
              key={recordId}
              recordId={recordId}
              selectedRow={rowIndex}
              onSelectBeat={(index, recordBeatIndex) => {

                setLabel("");

                setOffset(
                  Math.floor(recordBeatIndex / pageSize)
                  * pageSize
                );

                setSelectedRow(index);

              }}
            />

            <div className="explorer-grid">

              <section className="panel">

                <div className="panel-header">

                  <div>
                    <h2>ECG waveform</h2>
                    <p>
                      Normalized 255-sample heartbeat
                    </p>
                  </div>

                  {heartbeat.data && (

                    <span className="class-pill">
                      Reference: {heartbeat.data.reference_label}
                    </span>

                  )}

                </div>

                {heartbeat.loading && (
                  <div className="empty-state">
                    Loading waveform...
                  </div>
                )}

                {heartbeat.error && (
                  <p className="error-text">
                    {heartbeat.error}
                  </p>
                )}

                {heartbeat.data && (

                  <Plot

                    data={[{
                      x: heartbeat.data.time_seconds.map(
                        (value) => value * 1000
                      ),
                      y: heartbeat.data.waveform,
                      type: "scatter",
                      mode: "lines",
                      line: {
                        color: "#07866f",
                        width: 2.5,
                      },
                      hovertemplate:
                        "%{x:.1f} ms<br>Amplitude: %{y:.3f}<extra></extra>",
                    }]}

                    layout={{
                      autosize: true,
                      height: 350,
                      margin: {
                        l: 55,
                        r: 15,
                        t: 25,
                        b: 55,
                      },
                      paper_bgcolor: "#ffffff",
                      plot_bgcolor: "#f8fbfa",
                      xaxis: {
                        title: { text: "Time relative to R peak (ms)" },
                        gridcolor: "#e0ebe7",
                      },
                      yaxis: {
                        title: { text: "Normalized amplitude" },
                        gridcolor: "#e0ebe7",
                      },
                      shapes: [{
                        type: "line",
                        x0: 0,
                        x1: 0,
                        y0: 0,
                        y1: 1,
                        yref: "paper",
                        line: {
                          color: "#94a3b8",
                          dash: "dot",
                        },
                      }],
                    }}

                    config={plotConfig}
                    useResizeHandler
                    style={{ width: "100%" }}

                  />

                )}

                {heartbeat.data && (

                  <div className="waveform-footer">
                    <span>Record {heartbeat.data.record_id}</span>
                    <span>{heartbeat.data.beat_uid}</span>
                  </div>

                )}

              </section>


              <section className="panel">

                <h2>Model inference</h2>

                {modelControls}

                {prediction.loading && (
                  <div className="empty-state">
                    Running inference...
                  </div>
                )}

                {prediction.error && (
                  <p className="error-text">
                    {prediction.error}
                  </p>
                )}

                {prediction.data && (

                  <>

                    <div
                      className="prediction-result"
                      style={{
                        borderColor:
                          CLASS_COLORS[prediction.data.prediction],
                      }}
                    >

                      <span>Predicted heartbeat</span>

                      <strong
                        style={{
                          color:
                            CLASS_COLORS[prediction.data.prediction],
                        }}
                      >
                        {prediction.data.prediction}
                      </strong>

                      <b>
                        {CLASS_NAMES[prediction.data.prediction]}
                      </b>

                      <small>
                        Reference: {prediction.data.reference_label}
                        {" · "}
                        {prediction.data.correct
                          ? "Matches annotation"
                          : "Prediction mismatch"}
                      </small>

                    </div>

                    <h3>Class probabilities</h3>

                    {CLASSES.map((name) => (

                      <div
                        className="probability-row"
                        key={name}
                      >

                        <div>
                          <span>
                            {name} · {CLASS_NAMES[name]}
                          </span>

                          <strong>
                            {(
                              prediction.data!.probabilities[name]
                              * 100
                            ).toFixed(1)}%
                          </strong>
                        </div>

                        <div className="probability-track">

                          <div
                            style={{
                              width: `${prediction.data!.probabilities[name] * 100
                                }%`,
                              background: CLASS_COLORS[name],
                            }}
                          />

                        </div>

                      </div>

                    ))}

                  </>

                )}

              </section>

            </div>


            {heartbeat.data && (

  <ExplanationPanel

    key={`${heartbeat.data.row_index}-${model}-${stage}`}

    rowIndex={heartbeat.data.row_index}

    model={model}

    stage={stage}

    waveform={heartbeat.data.waveform}

    timeSeconds={heartbeat.data.time_seconds}

  />

)}


            {heartbeat.data && (

              <section className="panel">

                <h2>Engineered features</h2>

                <div className="feature-grid">

                  {Object.entries(
                    heartbeat.data.features
                  ).map(([name, values]) => (

                    <div className="feature-card" key={name}>

                      <h3>{name.toUpperCase()}</h3>

                      <div className="feature-values">

                        {values.map((value, index) => (

                          <div key={index}>
                            <span>
  {heartbeat.data?.feature_names?.[name]?.[index]
    ?? `Feature ${index + 1}`}
</span>
                            <b>
                              {value == null
                                ? "Missing"
                                : value.toFixed(4)}
                            </b>
                          </div>

                        ))}

                      </div>

                    </div>

                  ))}

                </div>

              </section>

            )}

          </>

        )}


        {page === "benchmark" && (

          <>

            <section className="panel">

              <h2>Macro F1 across feature stages</h2>

              <Plot

                data={MODELS.map((name) => ({

                  x: [...STAGES],

                  y: STAGES.map(
                    (featureStage) =>
                      summary.data?.find(
                        (row) =>
                          row.model === name &&
                          row.stage === featureStage
                      )?.macro_f1 ?? null
                  ),

                  type: "scatter" as const,
                  mode: "lines+markers" as const,
                  name: MODEL_NAMES[name],

                  line: {
                    color: MODEL_COLORS[name],
                    width: 3,
                  },

                  marker: { size: 9 },

                }))}

                layout={{
                  autosize: true,
                  height: 400,
                  margin: {
                    l: 60,
                    r: 20,
                    t: 20,
                    b: 65,
                  },
                  yaxis: {
                    title: { text: "Macro F1" },
                    range: [0, 1],
                    gridcolor: "#e5e7eb",
                  },
                  legend: {
                    orientation: "h",
                    y: -0.18,
                  },
                }}

                config={plotConfig}
                useResizeHandler
                style={{ width: "100%" }}

              />

            </section>


            <section className="panel">

              <h2>Held-out performance</h2>

              <div className="table-wrap">

                <table>

                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>Stage</th>
                      <th>Macro F1</th>
                      <th>Accuracy</th>
                      <th>Balanced accuracy</th>
                      <th>MCC</th>
                    </tr>
                  </thead>

                  <tbody>

                    {summary.data?.map((row) => (

                      <tr key={`${row.model}-${row.stage}`}>

                        <td>{MODEL_NAMES[row.model]}</td>
                        <td>{row.stage}</td>

                        <td className="metric-highlight">
                          {formatMetric(row.macro_f1)}
                        </td>

                        <td>{formatMetric(row.accuracy)}</td>

                        <td>
                          {formatMetric(row.balanced_accuracy)}
                        </td>

                        <td>{formatMetric(row.mcc)}</td>

                      </tr>

                    ))}

                  </tbody>

                </table>

              </div>

              {summary.error && (
                <p className="error-text">{summary.error}</p>
              )}

            </section>


            <section className="panel">

              <h2>Detailed classification results</h2>

              {modelControls}

              <div className="details-grid">

                <div>

                  <div className="detail-score">

                    <span>Held-out macro F1</span>

                    <strong>
                      {formatMetric(selectedResult?.macro_f1)}
                    </strong>

                    <small>
                      95% CI:{" "}
                      {formatMetric(selectedResult?.macro_f1_ci_low)}
                      {" to "}
                      {formatMetric(selectedResult?.macro_f1_ci_high)}
                    </small>

                  </div>

                  <table>

                    <thead>
                      <tr>
                        <th>Class</th>
                        <th>Precision</th>
                        <th>Recall</th>
                        <th>F1</th>
                      </tr>
                    </thead>

                    <tbody>

                      {activeClassMetrics.map((row) => (

                        <tr key={row.class}>
                          <td>{row.class}</td>
                          <td>{formatMetric(row.precision)}</td>
                          <td>{formatMetric(row.recall)}</td>
                          <td>{formatMetric(row.f1)}</td>
                        </tr>

                      ))}

                    </tbody>

                  </table>

                </div>


                <div>

                  <h3>Confusion matrix</h3>

                  {detailedMetrics.data && (

                    <Plot

                      data={[{
                        z: detailedMetrics.data.confusion_matrix,
                        x: [...CLASSES],
                        y: [...CLASSES],
                        type: "heatmap",
                        colorscale: "Blues",
                        texttemplate: "%{z}",
                        hovertemplate:
                          "Reference: %{y}<br>Prediction: %{x}<br>Count: %{z}<extra></extra>",
                        showscale: false,
                      }]}

                      layout={{
                        height: 330,
                        autosize: true,
                        margin: {
                          l: 65,
                          r: 25,
                          t: 15,
                          b: 60,
                        },
                        xaxis: {
                          title: { text: "Predicted class" },
                        },
                        yaxis: {
                          title: { text: "Reference class" },
                          autorange: "reversed",
                        },
                      }}

                      config={plotConfig}
                      useResizeHandler
                      style={{ width: "100%" }}

                    />

                  )}

                  {detailedMetrics.error && (
                    <p className="error-text">
                      {detailedMetrics.error}
                    </p>
                  )}

                </div>

              </div>

            </section>

          </>

        )}


        {page === "statistics" && (

          <>

            <section className="panel">

              <h2>Bootstrap confidence intervals</h2>

              <Plot

                data={MODELS.map((name) => ({

                  x: [...STAGES],

                  y: STAGES.map(
                    (featureStage) =>
                      summary.data?.find(
                        (row) =>
                          row.model === name &&
                          row.stage === featureStage
                      )?.macro_f1 ?? null
                  ),

                  type: "scatter" as const,
                  mode: "markers" as const,
                  name: MODEL_NAMES[name],

                  marker: {
                    color: MODEL_COLORS[name],
                    size: 10,
                  },

                  error_y: {

                    type: "data" as const,
                    symmetric: false,
                    visible: true,

                    array: STAGES.map(
                      (featureStage) => {

                        const row = summary.data?.find(
                          (item) =>
                            item.model === name &&
                            item.stage === featureStage
                        );

                        return row
                          ? row.macro_f1_ci_high - row.macro_f1
                          : 0;

                      }
                    ),

                    arrayminus: STAGES.map(
                      (featureStage) => {

                        const row = summary.data?.find(
                          (item) =>
                            item.model === name &&
                            item.stage === featureStage
                        );

                        return row
                          ? row.macro_f1 - row.macro_f1_ci_low
                          : 0;

                      }
                    ),

                  },

                }))}

                layout={{
                  autosize: true,
                  height: 430,
                  margin: {
                    l: 65,
                    r: 25,
                    t: 20,
                    b: 65,
                  },
                  yaxis: {
                    title: { text: "Macro F1" },
                    range: [0, 1],
                  },
                  legend: {
                    orientation: "h",
                    y: -0.18,
                  },
                }}

                config={plotConfig}
                useResizeHandler
                style={{ width: "100%" }}

              />

            </section>


            <section className="panel">

              <h2>Paired performance contrasts</h2>

              <p className="muted">
                Differences in held-out macro F1 with
                recording-level bootstrap confidence intervals.
              </p>

              <div className="table-wrap">

                <table>

                  <thead>
                    <tr>
                      <th>New configuration</th>
                      <th>Reference configuration</th>
                      <th>Difference</th>
                      <th>95% CI</th>
                      <th>Excludes zero</th>
                    </tr>
                  </thead>

                  <tbody>

                    {contrasts.data?.map((row, index) => (

                      <tr key={index}>

                        <td>
                          {MODEL_NAMES[row.new_model]}{" "}
                          {row.new_stage}
                        </td>

                        <td>
                          {MODEL_NAMES[row.old_model]}{" "}
                          {row.old_stage}
                        </td>

                        <td className={
                          row.difference >= 0
                            ? "positive"
                            : "negative"
                        }>
                          {row.difference >= 0 ? "+" : ""}
                          {formatMetric(row.difference)}
                        </td>

                        <td>
                          {formatMetric(row.ci_low)}
                          {" to "}
                          {formatMetric(row.ci_high)}
                        </td>

                        <td>

                          <span className={
                            row.excludes_zero
                              ? "yes-pill"
                              : "neutral-pill"
                          }>
                            {row.excludes_zero ? "Yes" : "No"}
                          </span>

                        </td>

                      </tr>

                    ))}

                  </tbody>

                </table>

              </div>

              {contrasts.error && (
                <p className="error-text">{contrasts.error}</p>
              )}

            </section>

          </>

        )}


        {page === "downloads" && (

  <ResearchDownloads />

)}


{page === "copilot" && (

  <ResearchCopilot />

)}


        <footer>
          CardioNexus · Research use only ·
          Not intended for clinical diagnosis
        </footer>

      </main>

    </div>

  );

}

export default App;