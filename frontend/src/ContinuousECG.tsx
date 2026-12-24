import { useEffect, useState } from "react";
import Plot from "react-plotly.js";
import { ChevronLeft, ChevronRight } from "lucide-react";


const API =
  import.meta.env.VITE_API_URL ||
  "http://127.0.0.1:8000";

const CLASSES = ["N", "S", "V", "F"] as const;

const COLORS: Record<string, string> = {
  N: "#059669",
  S: "#d97706",
  V: "#dc2626",
  F: "#7c3aed",
};

type SignalKind = "raw" | "filtered";


interface Marker {

  row_index: number;
  record_id: string;
  beat_uid: string;
  sample_index: number;
  annotation_index: number;
  time_seconds: number;
  original_symbol: string;
  reference_label: string;

}


interface Overview {

  record_id: string;
  channel_name: string;
  sampling_frequency: number;
  duration_seconds: number;
  time_seconds: number[];
  minimum_values: number[];
  maximum_values: number[];

}


interface Segment {

  record_id: string;
  channel_name: string;
  sampling_frequency: number;
  duration_seconds: number;
  start_seconds: number;
  end_seconds: number;
  number_of_returned_samples: number;
  time_seconds: number[];
  signal: number[];
  annotations: (Marker & {
    amplitude: number;
  })[];

}


interface AnnotationResponse {

  total: number;
  annotations: Marker[];

}


interface ContinuousECGProps {

  recordId: string;
  selectedRow?: number;

  onSelectBeat: (
    rowIndex: number,
    recordBeatIndex: number
  ) => void;

}


function useApi<T>(path: string) {

  const [result, setResult] = useState<{
    path: string;
    data: T | null;
    error: string | null;
  } | null>(null);


  useEffect(() => {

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
              : "Unable to load recording.",
        });

      });

    return () => controller.abort();

  }, [path]);


  return result?.path === path

    ? {
        data: result.data,
        error: result.error,
        loading: false,
      }

    : {
        data: null,
        error: null,
        loading: true,
      };

}


function formatTime(seconds: number) {

  const minutes = Math.floor(seconds / 60);

  const remainingSeconds = Math.floor(
    seconds % 60
  );

  return (
    String(minutes).padStart(2, "0") +
    ":" +
    String(remainingSeconds).padStart(2, "0")
  );

}


const chartConfig = {
  responsive: true,
  displaylogo: false,
  scrollZoom: true,
};


export default function ContinuousECG({
  recordId,
  selectedRow,
  onSelectBeat,
}: ContinuousECGProps) {

  const [kind, setKind] =
    useState<SignalKind>("filtered");

  const [start, setStart] =
    useState(0);

  const [windowSeconds, setWindowSeconds] =
    useState(10);


  const overview = useApi<Overview>(
    `/api/records/${recordId}/overview?kind=${kind}`
  );

  const annotations = useApi<AnnotationResponse>(
    `/api/records/${recordId}/annotations`
  );


  const totalDuration =
    overview.data?.duration_seconds ?? 0;

  const maxStart = Math.max(
    0,
    totalDuration - windowSeconds
  );

  const safeStart = overview.data
    ? Math.min(start, maxStart)
    : start;


  const segment = useApi<Segment>(
    `/api/records/${recordId}/signal?start=${safeStart}&duration=${windowSeconds}&kind=${kind}`
  );


  function navigateTo(seconds: number) {

    setStart(
      Math.max(
        0,
        Math.min(seconds, maxStart)
      )
    );

  }


  function selectMarker(rowIndex: number) {

    const position =
      annotations.data?.annotations.findIndex(
        (marker) => marker.row_index === rowIndex
      );

    if (position == null || position < 0) {

      return;

    }

    onSelectBeat(
      rowIndex,
      position
    );

  }


  return (

    <section className="panel continuous-panel">

      <div className="panel-header">

        <div>

          <h2>Continuous ECG recording</h2>

          <p>
            Record {recordId}
            {" · "}
            {overview.data?.channel_name ?? "Loading"}
            {" · "}
            {overview.data?.sampling_frequency ?? 360} Hz
          </p>

        </div>

        <span className="class-pill">

          {overview.data
            ? formatTime(totalDuration)
            : "Loading"}

        </span>

      </div>


      <div className="continuous-controls">

        <label>

          Signal representation

          <select
            value={kind}
            onChange={(event) =>
              setKind(event.target.value as SignalKind)
            }
          >

            <option value="filtered">
              Band-pass filtered
            </option>

            <option value="raw">
              Raw ECG
            </option>

          </select>

        </label>


        <label>

          Display window

          <select
            value={windowSeconds}
            onChange={(event) => {

              const seconds = Number(
                event.target.value
              );

              setWindowSeconds(seconds);

              setStart(
                Math.min(
                  start,
                  Math.max(
                    0,
                    totalDuration - seconds
                  )
                )
              );

            }}
          >

            {[5, 10, 20, 30, 60].map(
              (seconds) => (

                <option
                  key={seconds}
                  value={seconds}
                >
                  {seconds} seconds
                </option>

              )
            )}

          </select>

        </label>

      </div>


      <div className="timeline-header">

        <strong>Recording overview</strong>

        <span>
          Click the overview to navigate
        </span>

      </div>


      {overview.error && (

        <p className="error-text">
          {overview.error}
        </p>

      )}


      {overview.data && (

        <Plot

          data={[

            {
              x: overview.data.time_seconds,
              y: overview.data.minimum_values,
              type: "scatter",
              mode: "lines",
              line: {
                color: "#7eaca0",
                width: 0.6,
              },
              showlegend: false,
            },

            {
              x: overview.data.time_seconds,
              y: overview.data.maximum_values,
              type: "scatter",
              mode: "lines",
              fill: "tonexty",
              fillcolor: "rgba(7,134,111,0.20)",
              line: {
                color: "#07866f",
                width: 0.6,
              },
              showlegend: false,
            },

          ]}

          layout={{
            autosize: true,
            height: 125,

            margin: {
              l: 35,
              r: 20,
              t: 10,
              b: 40,
            },

            paper_bgcolor: "#ffffff",
            plot_bgcolor: "#f3f8f5",

            xaxis: {
              range: [0, totalDuration],
              title: { text: "Recording time (seconds)" },
              fixedrange: true,
            },

            yaxis: {
              visible: false,
              fixedrange: true,
            },

            shapes: [{
              type: "rect",
              x0: safeStart,
              x1: safeStart + windowSeconds,
              y0: 0,
              y1: 1,
              yref: "paper",
              fillcolor: "rgba(7,134,111,0.25)",
              line: {
                color: "#07866f",
                width: 2,
              },
            }],
          }}

          config={{
            responsive: true,
            displayModeBar: false,
            displaylogo: false,
          }}

          onClick={(event) => {

            const clickedTime = Number(
              event.points[0]?.x
            );

            if (Number.isFinite(clickedTime)) {

              navigateTo(
                clickedTime - windowSeconds / 2
              );

            }

          }}

          useResizeHandler

          style={{ width: "100%" }}

        />

      )}


      <div className="time-controls">

        <span>{formatTime(safeStart)}</span>

        <input
          type="range"
          aria-label="ECG recording timeline"
          min={0}
          max={maxStart}
          step={0.1}
          value={safeStart}
          disabled={!overview.data}
          onChange={(event) =>
            navigateTo(Number(event.target.value))
          }
        />

        <span>{formatTime(totalDuration)}</span>

      </div>


      <div className="window-navigation">

        <button
          className="secondary-button"
          disabled={safeStart <= 0}
          onClick={() =>
            navigateTo(safeStart - windowSeconds)
          }
        >

          <ChevronLeft size={16} />
          Previous window

        </button>

        <strong>

          {formatTime(safeStart)}
          {" to "}
          {formatTime(
            Math.min(
              safeStart + windowSeconds,
              totalDuration
            )
          )}

        </strong>

        <button
          className="secondary-button"
          disabled={
            !overview.data ||
            safeStart >= maxStart
          }
          onClick={() =>
            navigateTo(safeStart + windowSeconds)
          }
        >

          Next window
          <ChevronRight size={16} />

        </button>

      </div>


      {segment.loading && (

        <div className="empty-state">
          Loading continuous ECG segment...
        </div>

      )}


      {segment.error && (

        <p className="error-text">
          {segment.error}
        </p>

      )}


      {segment.data && (

        <>

          <Plot

            data={[

              {
                x: segment.data.time_seconds,
                y: segment.data.signal,
                type: "scatter" as const,
                mode: "lines" as const,
                name: "ECG",
                line: {
                  color: "#244b40",
                  width: 1.5,
                },
                hovertemplate:
                  "Time: %{x:.3f} s<br>Amplitude: %{y:.3f}<extra></extra>",
              },

              ...CLASSES.map((label) => {

                const markers =
                  segment.data!.annotations.filter(
                    (marker) =>
                      marker.reference_label === label
                  );

                return {

                  x: markers.map(
                    (marker) => marker.time_seconds
                  ),

                  y: markers.map(
                    (marker) => marker.amplitude
                  ),

                  customdata: markers.map(
                    (marker) => marker.row_index
                  ),

                  text: markers.map(
                    () => label
                  ),

                  type: "scatter" as const,

                  mode: "markers+text" as const,

                  name: label,

                  textposition: "top center" as const,

                  marker: {

                    color: COLORS[label],

                    size: markers.map(
                      (marker) =>
                        marker.row_index === selectedRow
                          ? 14
                          : 8
                    ),

                    line: {
                      color: "#ffffff",
                      width: 1,
                    },

                  },

                  hovertemplate:
                    "Class: %{text}<br>Time: %{x:.3f} s<extra></extra>",

                };

              }),

            ]}

            layout={{

              autosize: true,
              height: 340,

              margin: {
                l: 65,
                r: 20,
                t: 20,
                b: 60,
              },

              paper_bgcolor: "#ffffff",
              plot_bgcolor: "#f8fbfa",

              xaxis: {
                title: { text: "Recording time (seconds)" },
                range: [
                  segment.data.start_seconds,
                  segment.data.end_seconds,
                ],
                gridcolor: "#dce8e2",
              },

              yaxis: {
                title: { text: "Signal amplitude" },
                gridcolor: "#dce8e2",
              },

              legend: {
                orientation: "h",
                y: -0.2,
              },

              uirevision:
                `${recordId}-${safeStart}-${windowSeconds}-${kind}`,

            }}

            config={chartConfig}

            onClick={(event) => {

              const rowIndex =
                event.points[0]?.customdata;

              if (typeof rowIndex === "number") {

                selectMarker(rowIndex);

              }

            }}

            useResizeHandler

            style={{ width: "100%" }}

          />


          <div className="continuous-footer">

            <span>
              {segment.data.number_of_returned_samples
                .toLocaleString()} ECG samples
            </span>

            <span>
              {segment.data.annotations.length} retained beats
            </span>

            <span>
              Click a labeled heartbeat to inspect its prediction
            </span>

          </div>

        </>

      )}


      {annotations.error && (

        <p className="error-text">
          Heartbeat navigation unavailable:
          {" "}{annotations.error}
        </p>

      )}

    </section>

  );

}