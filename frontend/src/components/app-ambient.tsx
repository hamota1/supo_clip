export function AppAmbient() {
  return (
    <div className="app-ambient" aria-hidden="true">
      <div className="ambient-grid" />
      <div className="ambient-beam ambient-beam-one" />
      <div className="ambient-beam ambient-beam-two" />
      <div className="ambient-wave ambient-wave-one" />
      <div className="ambient-wave ambient-wave-two" />
      <div className="ambient-geometry">
        <span className="geometry-shape geometry-square geometry-square-one" />
        <span className="geometry-shape geometry-square geometry-square-two" />
        <span className="geometry-shape geometry-triangle geometry-triangle-one" />
        <span className="geometry-shape geometry-triangle geometry-triangle-two" />
        <span className="geometry-shape geometry-hexagon geometry-hexagon-one" />
        <span className="geometry-shape geometry-hexagon geometry-hexagon-two" />
        <span className="geometry-shape geometry-diamond geometry-diamond-one" />
        <span className="geometry-shape geometry-ring geometry-ring-one" />
        <span className="geometry-shape geometry-ring geometry-ring-two" />
      </div>
    </div>
  );
}
