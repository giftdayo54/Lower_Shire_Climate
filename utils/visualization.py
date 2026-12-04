import base64, io
import folium
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go


def raster_overlay_map(da2d, gdf, title, units, cmap="YlGnBu", vmin=None, vmax=None,
                       opacity=0.75, diverging=False, source="CHIRPS v2.0"):
    """Folium map with a transparent raster overlay, district outlines and a colourbar legend."""
    vals = da2d.values.astype(float)
    if diverging:
        lim = np.nanmax(np.abs(vals)) if vmax is None else vmax
        vmin, vmax, cmap = -lim, lim, "BrBG"
    vmin = np.nanmin(vals) if vmin is None else vmin
    vmax = np.nanmax(vals) if vmax is None else vmax
    norm = plt.Normalize(vmin, vmax)
    rgba = plt.get_cmap(cmap)(norm(vals))
    rgba[np.isnan(vals)] = 0
    ys, xs = da2d.y.values, da2d.x.values
    dx, dy = abs(xs[1] - xs[0]), abs(ys[1] - ys[0])
    bounds = [[ys.min() - dy / 2, xs.min() - dx / 2], [ys.max() + dy / 2, xs.max() + dx / 2]]
    minx, miny, maxx, maxy = gdf.total_bounds
    m = folium.Map(location=[(miny + maxy) / 2, (minx + maxx) / 2], zoom_start=9, tiles="OpenStreetMap")
    folium.raster_layers.ImageOverlay(image=rgba, bounds=bounds, opacity=opacity, name=title,
                                      origin="upper" if ys[0] > ys[-1] else "lower").add_to(m)
    folium.GeoJson(gdf.to_json(), name="Districts", style_function=lambda f: dict(
        color="#222", weight=2, fillOpacity=0), tooltip=folium.GeoJsonTooltip(["district"])).add_to(m)
    fig, ax = plt.subplots(figsize=(3, 0.5))
    cb = plt.colorbar(plt.cm.ScalarMappable(norm, plt.get_cmap(cmap)), cax=ax, orientation="horizontal")
    cb.set_label(units, fontsize=7); cb.ax.tick_params(labelsize=7)
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", transparent=False); plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode()
    m.get_root().html.add_child(folium.Element(
        f'<div style="position:fixed;bottom:20px;left:20px;z-index:9999;background:#fff;padding:6px 8px;'
        f'border-radius:6px;font:12px sans-serif"><b>{title}</b><br><img src="data:image/png;base64,{b64}"'
        f' width="200"><br><span style="color:#555">Source: {source}</span></div>'))
    folium.LayerControl().add_to(m)
    return m


def line_chart(df, title, ylabel, kind="line"):
    fig = go.Figure()
    for c in df.columns:
        fig.add_trace((go.Bar if kind == "bar" else go.Scatter)(x=df.index, y=df[c], name=c))
    fig.update_layout(title=title, yaxis_title=ylabel, hovermode="x unified", height=380,
                      margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.2))
    return fig
