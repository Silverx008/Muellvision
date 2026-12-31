# Regel-Log Labeln

Eine Regel pro Zeile, mit Datum und Beispielbild-ID. Klassennamen bleiben englisch (snake_case).

| Datum | Regel | Beispiel |
|---|---|---|
| 19.11.2026 | Bounding Box eng um das sichtbare Objekt, inklusive Deckel und Etikett. | – |
| 19.11.2026 | Objekte, die keiner der fünf Klassen angehören (Sortierrest), werden nicht gelabelt. | – |
| 19.11.2026 | Bilder ohne Objekt der fünf Klassen erhalten eine leere Label-Datei (Hintergrundbild). | – |
| 19.11.2026 | Verdeckte Objekte werden gelabelt, wenn mindestens ca. 30 % sichtbar sind. | – |
| 19.11.2026 | ~~Metall, das keine Dose ist (Schrauben, Besteck, Folie), wird nicht als `metal_can` gelabelt.~~ Ersetzt durch die Metallregel vom 31.12.2026. | – |
| 31.12.2026 | `pet_bottle`: Getränkeflaschen (Wasser, Limonade, Saft) aus klarem oder getöntem, durchsichtigem Kunststoff, auch gequetscht. | gequetschte PET-Wasserflasche |
| 31.12.2026 | `plastic_film`: Beutel, Tragetaschen, Verpackungs- und Schrumpffolien ab ca. Handflächengröße, unabhängig von der Farbe. | Tragetasche, Schrumpffolie |
| 31.12.2026 | `plastic_film` (**vorläufig**, Zustimmung Felix offen): auch klare, dünnwandige Schalen, Klappschalen und Blisterverpackungen, intakt oder gequetscht. Abweichung von Tabelle 5 des Konzepts, siehe Abschnitt „Abgrenzung der Kunststoffe“. | gequetschte klare Klappschale; klare Lebensmittelschale mit Rippen |
| 31.12.2026 | Formstabile Kunststoffe werden nicht gelabelt (Sortierrest): undurchsichtige oder farbige Schalen, Joghurtbecher, Kunststoffdosen, Shampoo- und Spülmittelflaschen, dickwandige Behälter. | Shampoo-Pumpflasche, Joghurtbecher, Margarinedose, Weithalsbehälter mit Fruchtstücken |
| 31.12.2026 | Soßenflaschen und milchig-trübe Kanister werden nicht gelabelt, auch wenn sie ein Getränk enthielten (**vorläufig**, Zustimmung Felix offen; im Konzept nicht genannt). | Senf-Quetschflasche, Milchkanister mit Griff |
| 31.12.2026 | `metal_can`: neben Getränke- und Konservendosen auch Aluminiumfolie und andere Metallobjekte (mit Felix abgestimmt). Der Label-Name bleibt `metal_can`. Abweichung von den Beispielen in Tabelle 5 des Konzepts (Alu- und Konservendosen); die dort genannte Zielfraktion „Fe- / NE-Metalle“ umfasst diese Objekte bereits. | Getränkedose, Aluminiumfolie |
| 31.12.2026 | Pappbecher werden nicht gelabelt, also auch nicht als `beverage_carton` (**vorläufig**, Bestätigung offen). Tabelle 5 nennt für diese Klasse nur Milch- und Saftkartons. | Pappbecher |

## Abgrenzung der Kunststoffe (Stand 31.12.2026)

Entscheidend sind Material und Wandstärke, nicht der Zustand: Ein gequetschtes Objekt erhält dasselbe Label wie
ein intaktes. Die Fragen werden der Reihe nach geprüft, die erste zutreffende entscheidet:

1. Ist es eine Getränkeflasche aus klarem oder getöntem, durchsichtigem Kunststoff? → `pet_bottle`
2. Ist es ein Beutel, eine Tragetasche oder eine Folie ab ca. Handflächengröße? → `plastic_film`
3. Ist es eine andere Flasche oder ein dickwandiger Behälter? → kein Label
4. Ist es eine Schale, Klappschale oder Blisterverpackung, durch die man hindurchsehen kann **und** deren Wand
   sich von Hand zerknüllen ließe? → `plastic_film` (vorläufig)
5. Alle übrigen Kunststoffe → kein Label

- Bleibt nach dem Löschen einer Bounding Box kein Objekt übrig, bleibt das Bild als Hintergrundbild im Datensatz.
- Unklare Fälle werden gemeinsam entschieden und hier ergänzt.
- Die Regel gilt gleichermaßen für die öffentlichen Bilder und die eigenen Testbilder. Sonst sind die Ergebnisse
  nicht vergleichbar.
- Bis zur gemeinsamen Entscheidung bleiben vorhandene Bounding Boxes auf klaren, dünnwandigen Schalen erhalten.
  Die Bildnamen werden notiert, damit die Änderung rückgängig gemacht werden kann.

**Begründung der Erweiterung:** Klare, dünnwandige Verpackungen ähneln Folien im Bild stark (Transparenz, Glanz,
Knitterstruktur). Ohne die Erweiterung gälte nahezu gleich aussehender Kunststoff einmal als `plastic_film` und
einmal als Hintergrund. Die Begründung ist rein visuell und folgt nicht der Sortierpraxis, in der PET-Schalen eine
eigene Fraktion bilden (Der Grüne Punkt, [Rohstofffraktionsspezifikation 328-5 PET-Schalen](https://www.gruener-punkt.de/fileadmin/Dateien/Downloads/PDFs/Rohstofffraktionsspezifikationen2024/April/DOC-23-50743_-_Rohstofffraktionsspezifikation_328-5_PET-Schalen_-_v1.00.0001.pdf)).

**Einschränkung:** `plastic_film` enthält damit Folien und klare Schalen. Klare Schalen ähneln zudem gequetschten
PET-Flaschen; Verwechslungen zwischen `pet_bottle` und `plastic_film` sind in der Konfusionsmatrix zu prüfen.
