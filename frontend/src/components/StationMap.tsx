import { useEffect, useRef } from "react";
import L from "leaflet";

export interface StationPoint {
  code: string;
  name: string;
  region: string;
  country: string;
  scope: string;
  latitude: number;
  longitude: number;
  elevation_m: number;
}

export function StationMap({
  stations,
  selectedCode,
  onSelect,
  heightClass = "h-72",
}: {
  stations: StationPoint[];
  selectedCode: string;
  onSelect?: (code: string) => void;
  heightClass?: string;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const layerRef = useRef<L.LayerGroup | null>(null);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    const map = L.map(containerRef.current, { center: [11.2, 78.5], zoom: 6, scrollWheelZoom: false });
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap contributors",
    }).addTo(map);
    layerRef.current = L.layerGroup().addTo(map);
    mapRef.current = map;
    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  useEffect(() => {
    const layer = layerRef.current;
    const map = mapRef.current;
    if (!layer || !map) return;
    layer.clearLayers();
    stations.forEach((st) => {
      const isSel = st.code === selectedCode;
      const marker = L.circleMarker([st.latitude, st.longitude], {
        radius: isSel ? 9 : 6,
        color: isSel ? "#0f2342" : "#0284c7",
        weight: isSel ? 3 : 1.5,
        fillColor: isSel ? "#0ea5e9" : "#38bdf8",
        fillOpacity: 0.85,
      });
      marker.bindTooltip(`${st.name} (${st.code}) • ${st.elevation_m}m`, { direction: "top" });
      marker.on("click", () => onSelect?.(st.code));
      marker.addTo(layer);
      if (isSel) {
        map.setView([st.latitude, st.longitude], st.scope === "tamil_nadu" ? 7 : 5, { animate: true });
      }
    });
  }, [stations, selectedCode, onSelect]);

  return <div ref={containerRef} className={`${heightClass} w-full rounded-xl border border-slate-200`} />;
}
