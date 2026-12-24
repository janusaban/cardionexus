import { useEffect, useRef, useState } from "react";
import Plot from "react-plotly.js";

import "./App.css";


const API =
  import.meta.env.VITE_API_URL ||
  "http://127.0.0.1:8000";


interface WaveformRegion {

  start_sample: number;
  end_sample_exclusive: number;
  start_ms: number;
  end_ms: number;
  perturbed_probability: number;
  importance: number;
  absolute_importance: number;

}


interface FeatureImportance {

  feature: string;
  original_value: number | null;
  replacement_value: number;
  perturbed_probability: number;
  importance: number;
  absolute_importance: number;

}


interface Explanation {

  model: string;
  stage: string;
  prediction: string;
  original_probability: number;
  method: string;
  waveform_importance: WaveformRegion[];
  auxiliary_importance: FeatureImportance[];
  perturbations_evaluated: number;

}


interface Props {

  rowIndex: number;
  model: string;
  stage: string;
  waveform: number[];
  timeSeconds: number[];

}


function formatValue(value: number | null) {

  return value == null
    ? "Missing"
    : value.toFixed(4);

}


function formatImportance(value: number) {

  const percentagePoints = value * 100;

  return (
    (percentagePoints > 0 ? "+" : "") +
    percentagePoints.toFixed(4)
  );

}


export default function ExplanationPanel({
  rowIndex,
  model,
  stage,
  waveform,
  timeSeconds,
}: Props) {

  const [result, setResult] =
    useState<Explanation | null>(null);

  const [loading, setLoading] =
    useState(false);

  const [error, setError] =
    useState<string | null>(null);

  const request =
    useRef<AbortController | null>(null);


  useEffect(() => {

    return () => request.current?.abort();

  }, []);


  async function explainPrediction() {

    request.current?.abort();

    const controller = new AbortController();

    request.current = controller;

    setLoading(true);
    setError(null);


    try {

      const response = await fetch(
        `${API}/api/beats/${rowIndex}/explain?model=${model}&stage=${stage}`,
        {
          signal: controller.signal,
        }
      );

      if (!response.ok) {

        throw new Error(
          `Explanation failed: ${response.status}`
        );

      }

      const data =
        await response.json() as Explanation;

      setResult(data);

    } catch (error: unknown) {

      if (!controller.signal.aborted) {

        setError(
          error instanceof Error
            ? error.message
            : "Unable to explain prediction."
        );

      }

    } finally {

      if (!controller.signal.aborted) {

        setLoading(false);

      }

    }

  }


  const maxImportance = result

    ? Math.max(
        ...result.waveform_importance.map(
          (region) => region.absolute_importance
        ),
        1e-12
      )

    : 1;


  const strongestRegion =
    result?.waveform_importance.reduce(
      (strongest, region) =>
        region.absolute_importance >
        strongest.absolute_importance
          ? region
          : strongest
    );


  return (

    <section className="panel explanation-panel">

      <div className="panel-header">

        <div>

          <h2>Model explanation</h2>

          <p>
            Local sensitivity to waveform and
            engineered feature perturbations
          </p>

        </div>

        <button
          className="explain-button"
          onClick={explainPrediction}
          disabled={loading}
        >

          {loading
            ? "Explaining..."
            : "Explain prediction"}

        </button>

      </div>


      {error && (

        <p className="error-text">
          {error}
        </p>

      )}


      {!result && !loading && (

        <div className="empty-state">

          Select Explain prediction to inspect
          model sensitivity for this heartbeat.

        </div>

      )}


      {loading && (

        <div className="empty-state">
          Evaluating input perturbations...
        </div>

      )}


      {result && (

        <>

          <div className="explanation-summary">

            <div>

              <span>Predicted class</span>

              <strong>
                {result.prediction}
              </strong>

            </div>

            <div>

              <span>Model probability</span>

              <strong>
                {(
                  result.original_probability * 100
                ).toFixed(2)}%
              </strong>

            </div>

            <div>

              <span>Feature stage</span>

              <strong>
                {result.stage}
              </strong>

            </div>

            <div>

              <span>Perturbations</span>

              <strong>
                {result.perturbations_evaluated}
              </strong>

            </div>

          </div>


          <h3>Waveform sensitivity map</h3>

          <Plot

            data={[{

              x: timeSeconds.map(
                (value) => value * 1000
              ),

              y: waveform,

              type: "scatter",

              mode: "lines",

              line: {
                color: "#244b40",
                width: 2.5,
              },

              hovertemplate:
                "%{x:.1f} ms<br>Amplitude: %{y:.3f}<extra></extra>",

            }]}

            layout={{

              autosize: true,

              height: 320,

              margin: {
                l: 60,
                r: 20,
                t: 15,
                b: 55,
              },

              paper_bgcolor: "#ffffff",

              plot_bgcolor: "#f8fbfa",

              xaxis: {
                title: {
                  text: "Time relative to R peak (ms)",
                },
              },

              yaxis: {
                title: {
                  text: "Normalized amplitude",
                },
              },

              shapes: result.waveform_importance.map(
                (region) => ({

                  type: "rect" as const,

                  xref: "x" as const,

                  yref: "paper" as const,

                  x0: region.start_ms - 1.3889,

                  x1: region.end_ms + 1.3889,

                  y0: 0,

                  y1: 1,

                  fillcolor:
                    region.importance >= 0
                      ? "#dc2626"
                      : "#2563eb",

                  opacity: Math.min(
                    0.6,
                    (
                      region.absolute_importance /
                      maxImportance
                    ) * 0.6
                  ),

                  line: { width: 0 },

                  layer: "below" as const,

                })
              ),

            }}

            config={{
              responsive: true,
              displaylogo: false,
            }}

            useResizeHandler

            style={{ width: "100%" }}

          />


          <div className="explanation-legend">

            <span>
              <i className="red-marker" />
              Probability decreases when masked
            </span>

            <span>
              <i className="blue-marker" />
              Probability increases when masked
            </span>

          </div>


          {strongestRegion && (

            <div className="explanation-finding">

              <strong>
                Most sensitive waveform region:
              </strong>

              {" "}

              {strongestRegion.start_ms.toFixed(1)}
              {" to "}
              {strongestRegion.end_ms.toFixed(1)} ms

              {" · "}

              Probability drop:{" "}

              {formatImportance(
                strongestRegion.importance
              )} percentage points.

            </div>

          )}


          {result.auxiliary_importance.length > 0 && (

            <>

              <h3>Auxiliary feature sensitivity</h3>

              <Plot

                data={[{

                  x: result.auxiliary_importance.map(
                    (feature) =>
                      feature.importance * 100
                  ),

                  y: result.auxiliary_importance.map(
                    (feature) => feature.feature
                  ),

                  type: "bar",

                  orientation: "h",

                  marker: {

                    color:
                      result.auxiliary_importance.map(
                        (feature) =>
                          feature.importance >= 0
                            ? "#dc2626"
                            : "#2563eb"
                      ),

                  },

                  hovertemplate:
                    "%{y}<br>Probability drop: %{x:.4f} pp<extra></extra>",

                }]}

                layout={{

                  autosize: true,

                  height: Math.max(
                    250,
                    result.auxiliary_importance.length * 29 + 65
                  ),

                  margin: {
                    l: 180,
                    r: 25,
                    t: 15,
                    b: 65,
                  },

                  xaxis: {
                    title: {
                      text: "Probability drop (percentage points)",
                    },
                    zeroline: true,
                    zerolinecolor: "#94a3b8",
                  },

                  yaxis: {
                    autorange: "reversed",
                  },

                }}

                config={{
                  responsive: true,
                  displaylogo: false,
                }}

                useResizeHandler

                style={{ width: "100%" }}

              />


              <div className="table-wrap">

                <table>

                  <thead>

                    <tr>
                      <th>Feature</th>
                      <th>Original value</th>
                      <th>Training median</th>
                      <th>Probability drop (pp)</th>
                    </tr>

                  </thead>

                  <tbody>

                    {result.auxiliary_importance.map(
                      (feature) => (

                        <tr key={feature.feature}>

                          <td>
                            {feature.feature}
                          </td>

                          <td>
                            {formatValue(
                              feature.original_value
                            )}
                          </td>

                          <td>
                            {formatValue(
                              feature.replacement_value
                            )}
                          </td>

                          <td>
                            {formatImportance(
                              feature.importance
                            )}
                          </td>

                        </tr>

                      )
                    )}

                  </tbody>

                </table>

              </div>

            </>

          )}


          {result.auxiliary_importance.length === 0 && (

            <p className="muted">

              Stage S1 uses the ECG waveform
              without auxiliary features.

            </p>

          )}


          <p className="explanation-note">

            Local perturbation measures model
            sensitivity for the selected heartbeat.
            It does not establish clinical or
            causal importance.

          </p>

        </>

      )}

    </section>

  );

}