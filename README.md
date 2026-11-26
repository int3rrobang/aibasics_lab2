# Класифікація агентних обв’язок (Harness) за трейсами LLM (Лабораторна робота №2 — ОШІ)

**Курс:** Основи штучного інтелекту (практична група Марченка)  
**Модель:** `Qwen3.8-27B` ([`FineEnvs/qwen38-27b-harbor-rollouts`](https://huggingface.co/datasets/FineEnvs/qwen38-27b-harbor-rollouts))  
**Задача:** 3-класова класифікація тексту з учителем — зафіксувавши саму LLM та набір задач, визначити лише за текстом, яка саме агентна обв’язка (`claude-code`, `codex` чи `mini-swe-agent`) згенерувала відповідь.

> **Короткий підсумок:** На фінальних звітах (`3 класи`, `432` тестові приклади) точність монотонно зростає зі складністю моделі: **контроль лише за довжиною `0.516` → Naive Bayes `0.678` → TF-IDF LogReg `0.813` → `DeBERTa-v3-base` `0.857`**. Додаткова абляція на внутрішніх міркуваннях (`reasoning`, `claude-code` vs. `codex`) пояснює **чому**: середина міркувань практично не відрізняється від випадкового вгадування (**`0.524`**), тоді як перша й остання репліки міркувань (~16 слів) дають **`0.723`** — тобто класифікатор ловить **протокол звітування та промпт-ритуали обв’язки**, а не зміну стилю самого розв’язання задачі.

---

## 1. Датасет і контроль витоку даних

Дані відтворювано завантажено з Hugging Face Parquet-шардів скриптом [`scripts/fetch_fineenvs.py`](scripts/fetch_fineenvs.py) (SHA-256 зафіксовано у [`data/fineenvs/fineenvs_fetch_manifest.json`](data/fineenvs/fineenvs_fetch_manifest.json)) і зібрано в [`data/fineenvs/fineenvs_final_full.csv`](data/fineenvs/fineenvs_final_full.csv).

- **Відбір даних (`correctness == 1`):** у вихідному датасеті Hugging Face опубліковано лише верифіковані успішні запуски (`2 388 / 2 388` мають `correctness == 1.0`, на `866` задачах аналізу даних: `claude-code`: `781`, `codex`: `797`, `mini-swe-agent`: `810`). Це природно відсікає механічні помилки/таймаути різних обв’язок, але обмежує висновки успішними прогонами й робить обов’язковим узгодження задач.
- **Частина 1 (основна — 3 класи, канал `final`):** залишаємо лише задачі, успішно розв’язані **усіма 3 обв’язками** → **`719` задач × `3` = `2 157` рядків** (`719` на клас).
- **Частина 2 (додаткова — 2 класи, канал `reasoning`):** перетин задач `claude-code` + `codex` із непорожніми міркуваннями → **`747` задач × `2` = `1 494` рядки** (`747` на клас). У `mini-swe-agent` поле `reasoning` порожнє в `100%` випадків (`0/810`), тому її виключено, щоб класифікатор не навчився тривіального правила «порожньо → `mini-swe-agent`».
- **Розбиття (`GroupShuffleSplit` за `task_id`, `seed=42`, `64 / 16 / 20`):**
  - **Частина 1:** `1 380` train (`460` задач) / `345` val (`115` задач) / **`432` test** (`144` на обв’язку).
  - **Частина 2:** `954` train (`477` задач) / `240` val (`120` задач) / **`300` test** (`150` на обв’язку).
- **Навіщо потрібні ОБИДВА обмеження:**
  - **Узгодження задач (task matching)** гарантує, що всі 3 класи оцінюються на *точно тих самих задачах* (усуває перекіс за складністю/тематикою задач, який виникає через фільтрацію за успішними запусками).
  - **Групове розбиття за `task_id`** виключає появу однієї й тієї ж задачі одночасно в train і test (усуває запам’ятовування ключових слів задачі).
- **Очищення та парсинг:** видалено блоки коду, inline-код і шляхи до файлів; з множини кумулятивних знімків розмови (`conversations_json`) береться лише найдовший `role == "agent"` root (щоб не дублювати репліки), а `final` визначається як останнє повідомлення асистента з непорожнім текстом (пропускаючи порожні фінальні tool-call повідомлення). Детальніше — у [`docs/FINEENVS_CHANNEL_DESIGN.md`](docs/FINEENVS_CHANNEL_DESIGN.md).

### Приклади вхідних текстів (`final`, одна задача й одна модель у 3 обв’язках)

Реальні очищені рядки `final` із [`data/fineenvs/fineenvs_final_full.csv`](data/fineenvs/fineenvs_final_full.csv) (видно, що шляхи до файлів і inline-код вирізано, напр. `"written to ."`):

**Задача `0000_526_526258_qa_2` (`hard` — підрахунок патернів пропусків у панельних даних):**

| Harness | Слів | Очищений текст `final` |
|---|---:|---|
| `claude-code` | 65 | `Answer written to : **141205, 32568, 4824** Method: for each of the 178,597 household rows, I examined the 84 monthly columns (f.1_ENE_09 – f.1_DIC_15) and classified by missing-value pattern — **non-NA** (no missing months), **edge-NA** (missing values only at the edges; observed months form one contiguous block), and **interrupted** (an NA occurring between two observed months). The three groups sum exactly to the row count.` |
| `codex` | 76 | `141205,32568,4824 **Method** - 178,597 rows × 89 cols; 84 monthly columns ( ) analyzed for missingness. - **non-NA** (141,205): no missing months at all. - **edge-NA** (32,568): missing values only at the start end — valid readings form one contiguous block (includes 2,257 all-NA rows). - **interrupted** (4,824): at least one missing month inside the span of valid readings (gap in the middle). - The three groups sum to 178,597, a complete partition; written to .` |
| `mini-swe-agent` | 58 | `The answer has already been written. Summary: - **non-NA**: 141,205 rows (no missing values in the 72 months of the time series) - **edge-NA**: 32,568 rows (missing values limited to the leading trailing block of the series) - **interrupted**: 4,824 rows (missing values scattered between observed values) Total = 178,597, which matches the row count of the dataset.` |

**Задача `0000_539_539873_qa_3` (`medium` — місто Каліфорнії з найнижчим рівнем злочинності):**

| Harness | Слів | Очищений текст `final` |
|---|---:|---|
| `claude-code` | 15 | `Done. Lowest crime ratio: **Imperial3, 0.003402929980389895** (59 total offenses / 17,338 population), written to .` |
| `codex` | 37 | `Done. Computed total offenses (Violent crime + Property crime + Arson, with subtotals verified consistent) divided by population for all 460 cities. Imperial (17,338 pop, 59 offenses) has the lowest crime ratio at 0.003402929980389895, written to .` |
| `mini-swe-agent` | 37 | `The answer has been written to : **Imperial3, 0.003403** — this is the city with the lowest crime rate (total crime count (violent crime + property crime + arson) = 59, divided by a population of 17,338).` |

---

## 2. Частина 1 (Основна): 3-класова класифікація фінальних звітів (`final`)

Ноутбук: [`notebooks/Lab2_FineEnvs_Harness_Final.ipynb`](notebooks/Lab2_FineEnvs_Harness_Final.ipynb) (`n = 2 157`, test = `432`, випадкове вгадування = `0.3333`)

| Складність | Модель | Ознаки / налаштування | Test Acc | Macro-F1 | Час навчання |
|---|---|---|---:|---:|---:|
| — | Випадковий (chance) | — | 0.3333 | 0.3333 | — |
| Контроль | Length-only GBM | `final_words`, `final_chars` | 0.5162 | 0.5039 | ~0.83 с |
| **Низька** | **Multinomial Naive Bayes** | Word 1–2-gram TF-IDF (`sublinear_tf=True`) | **0.6782** | **0.6714** | 0.01 с |
| **Середня** | **Logistic Regression** | Word 1–2 + `char_wb` 3–5 TF-IDF (`balanced`) | **0.8125** | **0.8137** | 3.99 с |
| **Висока** | **`DeBERTa-v3-base`** | `max_len=256`, `lr=5e-6`, ≤7 ep (pat. 2), L4 fp32 | **0.8565** | **0.8560** | 282.8 с |

![Part 1: 3-Way Harness Classification on Final Output](figures/part1_3way_final.png)

**Що саме вивчають моделі:**
- **Компроміс «точність / швидкість»:** Naive Bayes навчається майже миттєво (`0.01 с`), TF-IDF LogReg дає найкращий баланс якості й часу (`0.813` за `4 с`), а `DeBERTa-v3-base` додає `+4.4 п.п.` (`0.857`) ціною ~`60×` довшого навчання завдяки врахуванню порядку слів і контексту.
- **Аналіз помилок:** `mini-swe-agent` відокремлюється найлегше (`0.919 → 0.951` F1; коротші фінальні відповіді, медіана `22` слова проти `35`, пасивні конструкції *"The answer has been written to..."*). Основна плутанина — між `claude-code` (`0.747 → 0.818` F1; `**жирний**`, `—`, *"steps"*, *"summary"*) і `codex` (`0.775 → 0.799` F1; списки `- `, *"wrote to"*, *"done"*).
- **Не лише markdown чи назви інструментів:** додаткова перевірка режимом `strict` (видалення markdown-пунктуації + 23 назв обв’язок/інструментів) на `final` знижує TF-IDF LogReg лише з `0.8125` до `0.7870` (`−2.55 п.п.`, причому видалення самих назв інструментів дає `0.00 п.п.` падіння). Тобто сигнал — це поєднання форматування **та** сталих мовних шаблонів звітування.
- **Зв’язок із системними промптами (спостережний аналіз сирих Parquet-шардів):**
  - `codex` (`19 822` символи): містить `9` згадок `"concise"`, `13` згадок `"bullet"` (цілий гайд по булітах), а перед умовою задачі вставляє `"files in the workspace"` та блок `<environment_context>`.
  - `claude-code` (`13 525` символів): `0` згадок `"concise"` / `"bullet"`; натомість задає GitHub-flavored markdown і прямий тон (*"state it plainly without hedging"*), а сам промпт насичений тире `—`.
  - `mini-swe-agent` (`62` символи): одне речення (*"You are a helpful assistant that can interact with a computer."*) без жодного гайду зі стилю звітування.

---

## 3. Частина 2 (Інтерпретація): Чи змінює харнесс `reasoning`?

Ноутбук: [`notebooks/Lab2_FineEnvs_Reasoning_Final.ipynb`](notebooks/Lab2_FineEnvs_Reasoning_Final.ipynb) · Скрипт абляцій: [`scripts/reasoning_bookends_logreg.py`](scripts/reasoning_bookends_logreg.py)  
Бінарна задача `claude-code` vs. `codex` (`n = 1 494`, test = `300`, chance = `0.5000`). Режим **`Strict`** додатково вирізає 23 назви обв’язок/інструментів (`claude`, `codex`, `bash`, `apply_patch` тощо) та markdown-пунктуацію (`[*`#>|\-_]`).

| Модель | Канал(и) | Baseline Acc | Strict Acc |
|---|---|---:|---:|
| Length-only LogReg (`log1p(words)`) | `final` / `reasoning` / `final + mid + reasoning` | 0.5067 / 0.5333 / 0.6933 | — |
| `DeBERTa-v3-base` (`512` tok) | `reasoning` | 0.5767 | — |
| Multinomial Naive Bayes | `reasoning` | 0.6100 | — |
| `ModernBERT-base` (`2048` tok, A100) | `reasoning` | 0.6667 | 0.6467 |
| TF-IDF LogReg | `reasoning` | 0.6767 | 0.6533 |
| TF-IDF LogReg | `final + mid + reasoning` | 0.8267 | 0.8167 |
| **`ModernBERT-base` (`2048` tok, A100)** | **`final + mid + reasoning`** | **0.8967** | **0.8467** |

> *Примітка про порядок каналів:* об’єднані рядки подано в порядку `final + mid + reasoning` (порядок `reasoning + mid + final` зміщує TF-IDF на ~1 п.п. — до `0.8367` / `0.8067`).

![Part 2: Baseline vs. Strict Ablation](figures/part2_channels_strict.png)

### Ефект «обкладинок» (Bookends): середина міркувань не залежить від обв’язки

Зрізи за словами й окремими кроками ([`scripts/reasoning_bookends_logreg.py`](scripts/reasoning_bookends_logreg.py)) пояснюють, чому `DeBERTa` (`512` токенів) просідає до `0.577` на довгих міркуваннях (~660 слів у середньому) і чому навіть 2048-токенний `ModernBERT` (`0.667`) лише зрівнюється з TF-IDF (`0.677`):

| Зріз `reasoning` | Baseline Acc | Strict Acc |
|---|---:|---:|
| Окремий середній крок (`1 014` тест. кроків) | — | **0.5237** |
| `middle 128w` (128 слів із середини) | 0.5367 | 0.5300 |
| Усі середні кроки (`1..-2` разом) | 0.6100 | 0.6100 |
| Лише останній крок (`last turn`, ~8 слів) | 0.6300 | 0.6333 |
| Лише перший крок (`turn 0`, ~8 слів) | 0.6433 | 0.6467 |
| Повний трейс `reasoning` (~660 слів у середньому) | 0.6767 | 0.6533 |
| `first 16w + last 16w` | 0.7067 | 0.7033 |
| **`turn 0 + last turn` (початок + кінець, ~16 слів)** | **0.7200** | **0.7233** |

![Strict Reasoning-Only Classification: Middle Noise vs. Bookend Rituals](figures/reasoning_bookends_strict.png)

- **Чому `DeBERTa` (`512` токенів) слабкий на `reasoning`:** обрізання довгого трейсу відрізає `last turn` — половину корисного сигналу.
- **Чому ~16 слів перемагають повний 660-слівний трейс (`0.723` vs. `0.653`):**
  - **`turn 0` (початок):** системний промпт Codex (`19.8k` символів) акцентує `"files in the workspace"` + `<environment_context>` (*"the file(s)"*); Claude Code частіше підхоплює формулювання задачі *"inspect **the data** first"*.
  - **`last turn` (завершення):** системний промпт Codex 9 разів вимагає стислості (*"Be concise"* → *"Keeping the final message concise"* / *"Complete."*), тоді як Claude Code відтворює завершення задачі *"then stop"* (*"Done. ... I'll stop here."*).
- **Зовнішня узгодженість:** наш майже нульовий результат на середині міркувань (`0.524`) для `Qwen3.8-27B` узгоджується зі [спостереженням Artificial Analysis](https://x.com/ArtificialAnlys/status/2125069743229125092), що, на відміну від GLM-5.3 та DeepSeek (які перемикають стиль міркувань між Codex і Claude Code), сімейство Qwen3.8 (`Qwen3.8 Max`) міркує однаково в обох обв’язках.

#### Приклади «обкладинок» (`turn 0` + `last turn`, ті самі задачі)

Реальні очищені перша й остання репліки внутрішніх міркувань (`reasoning`) із Parquet-шардів:

| Задача | Harness | `turn 0` (початок) | `last turn` (завершення) |
|---|---|---|---|
| `0001_234_1234901_qa_3` | `claude-code` | `Let's start by examining the data file.` | `Done. The answer has been written. I'll stop here.` |
| `0001_234_1234901_qa_3` | `codex` | `First, let's check the file.` | `Complete. The answer has been written.` |
| `0010_515_10515511_qa_1` | `claude-code` | `Let's start by examining the data files first.` | `Done. The answer has been written. As instructed, I'll stop here.` |
| `0010_515_10515511_qa_1` | `codex` | `First, let's start by examining the files inside` | `Complete. Answer: Firefox.` |
| `0000_539_539873_qa_3` *(з розд. 1)* | `claude-code` | `Let's start by inspecting the data file.` | `Done. The answer has already been written.` |
| `0000_539_539873_qa_3` *(з розд. 1)* | `codex` | `First, let's start by checking the data file.` | `Done. The answer has been written. Keeping the final message concise.` |

---

## 4. Література та джерела

- ***Idiosyncrasies in Large Language Models*** (`arXiv:2502.12150`, ICML 2025) — порівнює TF-IDF n-gram + LogReg із файнтюном нейронного класифікатора для атрибуції LLM; безпосередньо мотивує нашу лінійку `NB → TF-IDF LogReg → DeBERTa`.
- ***LIDAR: Who Is Behind the Harness?*** (`arXiv:2609.28559`) — ідентифікує *модель* за поведінкою в обв’язці; ми ставимо обернену задачу — фіксуємо модель і класифікуємо *обв’язку*.
- ***The Scaffold Effect in Coding Agents*** (`arXiv:2607.22585`; а також ***Harness or Model?***, `arXiv:2609.11987`) — показує, що для однієї й тієї ж LLM обв’язка суттєво змінює поведінку та витрати токенів.
- **Датасет:** [`FineEnvs/qwen38-27b-harbor-rollouts`](https://huggingface.co/datasets/FineEnvs/qwen38-27b-harbor-rollouts)

---

## 5. Відтворення та структура репозиторію

- **Виконані ноутбуки (зі збереженими виводами):**
  - [`notebooks/Lab2_FineEnvs_Harness_Final.ipynb`](notebooks/Lab2_FineEnvs_Harness_Final.ipynb) — Частина 1 (3-класова класифікація `final` + `DeBERTa-v3-base` + аналіз помилок)
  - [`notebooks/Lab2_FineEnvs_Reasoning_Final.ipynb`](notebooks/Lab2_FineEnvs_Reasoning_Final.ipynb) — Частина 2 (бінарний `reasoning`, комбіновані канали, `strict`-абляція, `ModernBERT-base`)
  - [`notebooks/Lab2_FineEnvs_Ablations_CPU.ipynb`](notebooks/Lab2_FineEnvs_Ablations_CPU.ipynb) — **CPU-зведення всіх абляцій** (~1–2 хв без GPU: `strict` на `final`, контроль довжини, word-slices, bookends + графік, аудит системних промптів)
- **Документація:** [`docs/FINEENVS_CHANNEL_DESIGN.md`](docs/FINEENVS_CHANNEL_DESIGN.md) (аудит парсера й вибір каналів)
- **Запуск абляцій за зрізами/кроками** (використовує вже доданий [`data/fineenvs/fineenvs_final_full.csv`](data/fineenvs/fineenvs_final_full.csv)):
  ```bash
  uv run python scripts/reasoning_bookends_logreg.py
  ```
- *(Опціонально)* **Повторне завантаження Parquet-шардів з Hugging Face** (199 МБ, у `.gitignore`, перевірка SHA-256):
  ```bash
  uv run python scripts/fetch_fineenvs.py
  ```
