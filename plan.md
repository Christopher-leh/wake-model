# Projektabschluss (Stand 20.12., nach Datencheck überarbeitet)

Ziel: Das Projekt abschließen. Drei Themen: den Fehler hinter der letzten Spalte verstehen, die Daten realistischer machen, Rand- und Anfangsbedingungen. Alles andere (3D, VPINN, Operatoren) gehört zur Masterarbeit.

## Geprüfte Fakten (aus den LES-Daten, z = 87,5 m)
| Frage | Ergebnis | Folge |
|---|---|---|
| Zeitschritt | Snapshots 1, 3, …, 239, also 120 Stück mit 1 s Abstand. Advektion ≈ 9,6 m/s bestätigt das. | `dt = 0.5` in `data.py` ist richtig (pro Index), `u_t` stimmt. Das Fenster ist 119 s lang, nicht 60 s. |
| Reichweite der Information | ≈ 1100 m im Fenster. Korrelation entlang der Strömung: 0,86 nach 10 s, 0,58 nach 30 s, 0,30 nach 60 s. | Nur die ersten ≈ 30 s (≈ 300 m) sind gut verwertbar. |
| Letzte Spalte | x = 15 883 (Spalten bei 12 355, 13 237, 14 119, 15 001, 15 883), Gebiet endet bei 16 519. | Dahinter liegen nur 636 m. |
| y periodisch? | Nein. Korrelation Rand zu Rand −0,24, zwischen Nachbarzeilen 0,82. | Keine sin/cos-Features in y. Die Seiten sind offene Ränder. |
| 2D-Divergenz der gefilterten Daten | Mittleres Quadrat 2,8e-2, beim Netz ≈ 6e-4. | Das Netz ist viel divergenzärmer als die Wahrheit. |
| Gaußfilter (20 m) gegen rohes Feld | Rel. L2: u 4,3 %, v 35 %. | So groß ist der Fehler auch bei perfektem Lernen der gefilterten Felder. |

## Befunde aus Lauf 2026-11-25_18-39-01
Der Ordner liegt nicht auf diesem Rechner, nur Screenshots. Test: u 7,5 %, v 79 %, p 302 % (Rel. L2).

- **u:** Der Fehler wächst ab x ≈ 15 500. Unten rechts ist er vor allem ein **falsch liegender Nachlauf**: In der Wahrheit liegt er bei y ≈ 180–270 (u ≈ 0,65–0,75), bei y ≈ 300–380 ist es schnell (u ≈ 1,0–1,1). Das Netz zieht ihn gerade hinter dem Rotor (y ≈ 320) weiter.
- **v:** Das Netz lernt nur die Ablenkung an den Rotoren. Der Filter erklärt nur einen kleinen Teil der 79 %.
- **p:** Die Rampe fällt stufenweise an jeder Rotorspalte. Mittlerer Schub: 7,4e-3 pro D. Steigung der wahren Druckrampe: 0,9e-3. Für 302 % Fehler braucht es zusätzlich ≈ 6,5e-3, zusammen also ziemlich genau der Schub. Das Netz gleicht den Schub offenbar fast ganz über den Druck aus.
- **In den Daten** bremst der Schub dagegen die Strömung: Das Ebenenmittel von u fällt von 11,2 auf 9,7 m/s, die Konvektion trägt 4,3e-3.
- **Konvergenz:** Der Lauf endet bei ≈ 2130 Epochen, `best_epoch` = 2000. Die Verluste fallen noch.

## 1. Druckrampe: 2D-Kontinuität als Verdächtige
**Hypothese:** Bremst ein Rotor die Strömung, weicht in 3D Luft nach oben aus (w). Mit erzwungenem u_x + v_y = 0 geht das nicht, das Ebenenmittel von u kann kaum sinken. Der Schub landet im Druck.

**Test:** drei Läufe mit `pde_weight_cont` = 1 / 0,1 / 0, sonst gleich.
- **Dafür spricht:** Die Rampe wird flacher und das Ebenenmittel von u fällt stromab wie in den Daten.
- **Dagegen spricht:** Die Rampe bleibt. Dann liegt es an fehlenden Randbedingungen oder Termen.
- Neue Diagnose pro Lauf: lineare Steigung von p in x und Ebenenmittel von u über x, jeweils gegen die Wahrheit.

**Kein trainierbares konstantes F_x:** Es ist mit einer linearen Druckrampe austauschbar (nur p_x − F_x zählt, Druckdaten gibt es nicht). Der fehlende mittlere Impuls (Mittel von R1 = 1,2e-3 pro D) erklärt zudem nur etwa ein Fünftel der Rampe.

## 2. Fehler hinter der letzten Spalte
**Hypothese:** Die seitliche Lage des Nachlaufs ist dort kaum beobachtbar. Zu Beginn ist keine Information da, später ist sie alt.

**Anteil hinter der letzten Spalte (x > 15 900), den Information aus den Kegeln erreicht hat** (Kegel mit radius 20, 9,6 m/s):

| t | y 250–380 | alle y |
|---|---|---|
| 0 s | 0 % | 0 % |
| 20 s | 13 % | 3 % |
| 40 s | 45 % | 14 % |
| 60 s | 75 % | 27 % |
| 80 s | 99 % | 40 % |

- **Hovmöller-Plot** von |u_pred − u_true| über (x, t), einmal für y 250–380 und einmal für y < 600. Zusätzlich u_true und u_pred selbst plotten, dann sieht man den versetzten Nachlauf.
- **Erwartung:** Im Band y 250–380 sinkt der Fehler hinter der letzten Spalte ab t ≈ 40–80 s. Bleibt er hoch, reicht „nicht beobachtbar“ als Erklärung nicht.
- **Einflussmaske mit Alter:** Kegelpunkte mit 9,6 m/s verschieben, vorwärts und rückwärts in der Zeit. Fehler getrennt angeben für: Alter ≤ 30 s / älter / nie erreicht.

## 3. Daten realistischer machen
Jeweils als Variante neben der alten (`sampling = "cone" | "beams" | "random"`), immer nur eine Änderung:
1. **Feste Strahlen in Metern:** 13 Azimutwinkel über 42°, Messpunkte von 30 bis 550 m alle 30 m (18 pro Strahl). Ein Strahl pro Snapshot, ein Scan dauert damit 13 s. Das sind 15 × 18 = 270 Punkte pro Snapshot, rund 26 000 über die 96 Trainingszeitpunkte. Alle Punkte liegen im Gebiet, kein Strahl erreicht einen fremden Rotor (Spaltenabstand 882 m).
2. **Rohdaten statt gefilterter Ziele.** Optional über ≈ 30 m entlang des Strahls mitteln.
3. **Rauschen** 0,1–0,2 m/s.
4. **Nur die Geschwindigkeit entlang des Strahls** (Gl. 4) statt (u, v).
5. **Optional: Kraft aus Schub statt aus dem LES-Feld.** Ohne das die Ergebnisse als Obergrenze kennzeichnen.

## 4. Rand- und Anfangsbedingungen
- **Einlass (x_min):** u und v aus den Daten, zeitabhängig. Wirkt in 119 s nur bis x ≈ 12 100, also nicht auf das Gebiet hinter der letzten Spalte.
- **Seitenränder:** offen lassen.
- **Auslass (x_max):** p = 0 als Druckreferenz. Legt nur das Niveau fest, verhindert die Rampe nicht.
- **Anfangsbedingung nur als Diagnose:** ein Lauf mit vollem Feld bei t₀. Liegt der Nachlauf dann richtig, fehlte Information und nicht Physik.
- **Umsetzung:** `coords_bc`/`targets_bc` und `coords_ic`/`targets_ic` in `data.py`, je ein eigener Loss-Term mit eigenem Gewicht in `compute_loss`.

## Reihenfolge
1. **Auswertung bauen:** Skript für Hovmöller-Plot, Einflussmaske, p-Steigung und Ebenenmittel von u aus einem Checkpoint. Zusätzlich gegen das gefilterte Feld auswerten.
2. **Baseline neu rechnen** mit der aktuellen Config, aber mehr Epochen. Dauer festlegen, sobald der Validierungsfehler flach ist, und danach für alle Läufe gleich lassen.
3. **Kontinuitätstest** (`pde_weight_cont` 1 / 0,1 / 0), Gewicht für alles Weitere festlegen.
4. **Diagnose-Lauf mit Anfangsbedingung.**
5. **Strahlen, dann Rohdaten, dann Rauschen**, jeweils einzeln.
6. **Einlass und Auslass-Druck.**
7. **Abschlusstabelle:** Daten / + PDE / + PDE mit gewähltem Kontinuitätsgewicht / + Randbedingungen, je 3 Seeds. u und v mit L2 und NRMSE, nach Einflussmaske getrennt, dazu die p-Steigung.
8. Setup einfrieren, Bericht schreiben.

**Nächster Schritt: Punkt 1.** Als Test reicht zunächst ein kurzer Lauf, die Baseline kann danach parallel trainieren.

Ergebnis für den Bericht: was das PINN rekonstruieren kann, wo nicht und warum.

---

# Älterer Stand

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

## Nächste Schritte (Stand 18.12.)
**Überholt durch den Plan oben** (u. a. ist das Zeitfenster 119 s lang, nicht 60 s).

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