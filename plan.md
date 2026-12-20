 Timebox ist je ein bis zwei Wochen, damit wärst du etwa im Februar bei einer belastbaren Forschungsfrage.

| Blatt | Kernfrage | Code | Lesen |
|---|---|---|---|
| 1 | Kann das MLP den Schnitt rein aus Daten lernen? | Daten-Baseline, Entdimensionalisierung | Zhang & Zhao 2021 (2D) |
| 2 | Passen die JHTDB-Daten, und wie falsch ist 2D? | Ausschnitt laden, virtuelle Lidar, Divergenz-Check | JHTDB-wind-Paper |
| 3 | Rekonstruiert Lidar + NS das Feld vor einer Turbine? | PINN mit $(x, y, t)$, erste Ablation | Tian et al. 2024 |
| 4 | Was bringt der Turbinen-Term im Nachlauf? | Actuator-Disk-Kraft, volle Ablation | Digital Twin 2.4, Wang et al. 2024 |
| 5 | Lohnt sich 3D? | kleines 3D-PINN auf demselben Ausschnitt | Zhang & Zhao 2021 (3D), Chen et al. 2025 |

## Blatt 1: Daten-Baseline (aktueller Code)
- **Code:** `pde_weight = 0`, einige tausend Epochen, Outputs und Koordinaten mit $D$ und $U_\infty$ entdimensionalisieren.
- **Done:** 3×3-Plot und Rel. L2 für zwei oder drei Werte von `n_train`, drei Stichpunkte in `plan.md`.
- **Verboten:** PDE-Term anfassen, Architektur tunen.

## Blatt 2: JHTDB-Daten und virtuelle Lidar
- **Code:** Einen kleinen Ausschnitt laden und lokal speichern: ein bis zwei Turbinen, Nabenhöhenebene plus ein paar Ebenen darüber und darunter, wenige Minuten. Daraus Lidar-Messungen nach Gl. 4 des Papers erzeugen.
- **Divergenz-Check:** $u_x + v_y$ direkt aus den Daten per finiten Differenzen berechnen und mit $w_z$ vergleichen. Das braucht kein Netz und zeigt dir früh, wie stark die 2D-Annahme verletzt ist, getrennt für Anströmung und Nachlauf.
- **Done:** gespeicherter Ausschnitt, Plot der Lidar-Punkte über dem wahren Feld, Plot der Divergenz.

## Blatt 3: 2D-PINN vor der Turbine
- **Code:** Das einfachste Setting aus dem 2021er-Paper: Zeit als dritter Input, Lidar-Loss plus NS-Residuum, noch keine Turbinenkraft.
- **Ablation:** Derselbe Lauf nur mit dem Lidar-Loss. Das ist genau die Baseline, die im Digital-Twin-Paper fehlt.
- **Done:** Fehler für $u$ und $v$ mit und ohne Physik, Loss-Kurven der einzelnen Terme.

## Blatt 4: Turbinen-Term und Nachlauf
- **Code:** Gebiet auf den Nachlauf erweitern, Kraftterm aus den Schubdaten der Datenbank bauen.
- **Ablation:** nur Lidar, Lidar + NS, Lidar + NS + Turbine. Dazu ein Lauf mit Rauschen auf den Lidar-Daten.
- **Done:** Tabelle der Fehler für alle Varianten.

## Blatt 5: 2D gegen 3D
- **Code:** Dasselbe Setup als kleines 3D-PINN, mit Lidar-Daten aus einem horizontalen und einem vertikalen Schnitt.
- **Done:** Fehler auf der Nabenhöhenebene im Vergleich zu Blatt 4, dazu die Trainingszeit.

## Parallel: Operatoren
Lies ohne Zeitdruck etwa ein Paper pro Blatt: DeepONet, physik-informiertes DeepONet, dann der Vergleich von Lu et al. 2022. Wenn du es anfassen willst, bau ein Mini-DeepONet für Burgers mit variabler Anfangsbedingung. Das Problem kennst du schon aus deiner PINN-Übung.

## Entscheidungspunkt nach Blatt 5
Dann hast du Zahlen zu den drei Kandidaten für die Forschungsfrage: Ablation und Rauschen, 2D gegen 3D, Generalisierung über Operatoren. Damit gehst du zum Betreuer und legst das Thema fest.

## Dein Test mit beiden Datensätzen
Als Test, ob der Code auf beiden läuft, ist das gut. Als Test für Generalisierung über den Yaw-Winkel taugt es kaum, weil sich die beiden Datensätze auch in Layout (6 × 10 gegen 2 × 4) und Atmosphäre (neutral gegen Tagesgang) unterscheiden. Welche Yaw-Winkel sie enthalten, habe ich nicht geprüft.

## Kaltstart für die nächste Session
In `train.py` `pde_weight` auf 0 setzen, Epochen auf 5000, starten.

Soll ich den Fahrplan als Notiz im Projekt „wake modeling“ ablegen? In deine `plan.md` kann ich gerade nicht schreiben, die Verbindung zu deinem Rechner ist im Moment weg.
## Nächste Schritte (Stand 18.12.)
Auslöser: Hinter den letzten Turbinen wird die Vorhersage fast konstant, weil dort keine Daten liegen. Ohne Daten (nur PDE) kommt eine komplett konstante Lösung heraus. Das ist erwartbar: Ohne Rand- und Anfangsbedingungen ist die Lösung nicht eindeutig, und eine gleichförmige Strömung erfüllt NS überall außer an den Rotoren.

### Feste Lidar-Strahlen statt zufälliger Punkte im Kegel (mit u und v)
- Parameter in Metern bzw. D statt in Gitterzellen: `n_beams`, Öffnungswinkel (`cone_angle`), `r_min`, `r_max`, `n_gates`. Der bisherige Kegel rechnet in Indizes, die Zellen sind aber nicht quadratisch (dx ≈ 18,4 m, dy ≈ 19,7 m).
- Pro Turbine: θ_k = linspace(−cone_angle, cone_angle, n_beams), r_j = linspace(r_min, r_max, n_gates), Punkte x = x_c − r·cos θ (stromauf), y = y_c + r·sin θ.
- Für alle Trainings-Zeitschritte dieselben Punkte, u und v per `RegularGridInterpolator` auf (x, y, t) holen.
- `n_train` wird abgeleitet: 15 × n_beams × n_gates × n_t. Mit 5 × 10 sind das etwa 72k Punkte, die stark korreliert sind. Zum Verkleinern lieber die Messrate reduzieren (jeden k-ten Zeitschritt).
- Punkte außerhalb des Gebiets verwerfen, Strahlen durch fremde Rotoren prüfen, Punktzahl beim Start ausgeben, Punkte über dem Feld plotten.
- Alte Varianten behalten: `sampling = "cone" | "beams" | "random"`.
- Später: nur die Geschwindigkeit entlang des Strahls als Messgröße (Gl. 4).

### Rand- und Anfangsbedingungen
- **Einlass (x_min):** u und v aus den Daten, zeitabhängig. Das ist realistisch (Lidar oder Mast vor dem Park).
- **Seitenränder:** prüfen, ob der Ausschnitt in y das ganze LES-Gebiet ist (periodisch) oder nur ein Ausschnitt (Dirichlet aus Daten oder offen lassen).
- **Auslass (x_max):** ∂u/∂x = 0 oder p = 0 als Druckreferenz.
- **Achtung, Zeitskala:** Das Gebiet ist etwa 5500 m lang, das Zeitfenster etwa 60 s (`dt` = 0,5 s prüfen!). Der Einlass beeinflusst nur die ersten rund 600 m (etwa 5 D). Der Bereich weit hinter den letzten Turbinen hängt fast nur von der Anfangsbedingung ab. Die Einlass-Bedingung allein löst das Problem dort also nicht.
- **Anfangsbedingung (t₀):** Das volle Feld ist unrealistisch, taugt aber als Test, ob die Physik ein Feld weitertragen kann. Realistischere Alternative: der Mean Flow als Startfeld.
- **Umsetzung:** `coords_bc`/`targets_bc` und `coords_ic`/`targets_ic` in `data.py`, je ein eigener Loss-Term mit eigenem Gewicht in `compute_loss`.
- **Test:** ein Lauf nur mit PDE plus Rand- und Anfangsbedingungen, ohne Daten. Bleibt er konstant, liegt das Problem an der PDE selbst: Kraftterm, nu_t oder die 2D-Kontinuität.
- **Danach eventuell:** "Respecting causality" (Wang, Sankaran & Perdikaris, CMAME 2024). Das Residuum bei tᵢ wird mit exp(−ε Σ_{k<i} L_k) gewichtet, späte Zeiten zählen erst, wenn frühe gelöst sind. Das hilft nur mit einer Anfangsbedingung.

### Reihenfolge
1. Strahlen-Sampling
2. Einlass-Randbedingung und Auslass-Druck
3. Test nur mit Physik
4. Ablation: Lidar / Lidar + PDE / Lidar + PDE + Rand- und Anfangsbedingungen, dabei auf den Bereich hinter den letzten Turbinen achten.
