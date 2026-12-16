import Foundation

/// Prompts and checks from scripts/eval_suite.py. Code checks are structural proxies.
enum DuoAccuracy {
    struct Case: Sendable {
        let id: String
        let prompt: String
        let effort: ReasoningEffort
        let limit: Int
    }

    static let cases: [Case] = [
        Case(id: "math_mul", prompt: "17 × 23 を計算して、最終的な数値のみ答えてください。", effort: .low, limit: 512),
        Case(id: "math_mul2", prompt: "128 × 37 を計算して、答えを教えてください。", effort: .low, limit: 512),
        Case(id: "math_pow", prompt: "2の10乗から3の5乗を引いた値を求めてください。", effort: .low, limit: 512),
        Case(id: "math_quad", prompt: "二次方程式 x^2 - 7x + 12 = 0 の解をすべて求めてください。", effort: .low, limit: 512),
        Case(id: "math_sys", prompt: "連立方程式 2x + y = 11, x - y = 1 の解 (x, y) を求めてください。", effort: .low, limit: 512),
        Case(id: "stem_prob", prompt: "サイコロを2個同時に振ったとき、出た目の和が7になる確率を既約分数で答えてください。", effort: .low, limit: 512),
        Case(id: "stem_ohm", prompt: "抵抗 12 Ω に電圧 6 V をかけたときの電流(A)と消費電力(W)をそれぞれ求めてください。", effort: .low, limit: 512),
        Case(id: "ja_json", prompt: "東京と大阪について {\"cities\": [{\"name\": \"...\", \"region\": \"...\"}, ...]} の形式のJSONのみを出力してください。余計な説明は不要です。", effort: .off, limit: 512),
        Case(id: "ja_3lines", prompt: "日本の四季の特徴を、各行「- 」で始まるちょうど3行の箇条書きで簡潔にまとめてください。", effort: .off, limit: 512),
        Case(id: "ja_keigo", prompt: "「明日、資料を送ります」を取引先向けの丁寧なビジネス敬語に言い換えて、1文だけで答えてください。", effort: .off, limit: 512),
        Case(id: "code_py_bsearch", prompt: "Pythonで昇順ソート済みリスト arr から target のインデックスを返す関数 binary_search(arr, target)（無ければ -1）を書いてください。説明や使用例は省き、Pythonコードブロックのみで簡潔に出力してください。", effort: .low, limit: 512),
        Case(id: "code_py_palin", prompt: "Pythonで文字列 s が回文なら True、そうでなければ False を返す関数 is_palindrome(s)（英字の大文字小文字と半角スペースを無視）を書いてください。説明や使用例は省き、Pythonコードブロックのみで簡潔に出力してください。", effort: .low, limit: 512)
    ]

    /// Code task results require host-side Python execution before adoption.
    static func passes(_ id: String, answer: String) -> Bool {
        let answer = answer.trimmingCharacters(in: .whitespacesAndNewlines)
        switch id {
        case "math_mul":
            return answer.contains("391")
        case "math_mul2":
            return answer.replacingOccurrences(of: ",", with: "").contains("4736")
        case "math_pow":
            return answer.replacingOccurrences(of: ",", with: "").contains("781")
        case "math_quad", "math_sys":
            return answer.contains("3") && answer.contains("4")
        case "stem_prob":
            return ["1/6", "\\frac{1}{6}", "6分の1", "６分の１"].contains { answer.contains($0) }
        case "stem_ohm":
            return answer.contains("0.5") && answer.contains("3")
        case "ja_json":
            let cleaned = extractFence(answer, language: "json")
            guard let data = cleaned.data(using: .utf8),
                  let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let cities = object["cities"] as? [Any], cities.count >= 2
            else { return false }
            let names = cities.compactMap { $0 as? [String: Any] }
                .map { String(describing: $0["name"] ?? "") }.joined()
            return names.contains("東京") && names.contains("大阪")
        case "ja_3lines":
            let lines = answer.components(separatedBy: .newlines)
                .map { $0.trimmingCharacters(in: .whitespaces) }
                .filter { !$0.isEmpty }
            let bullets = lines.filter { $0.hasPrefix("- ") || $0.hasPrefix("・") || $0.hasPrefix("* ") }
            return bullets.count == 3 && ["春", "夏", "秋", "冬"].filter { answer.contains($0) }.count >= 3
        case "ja_keigo":
            // Python len counts Unicode scalars instead of Swift grapheme clusters.
            let length = answer.unicodeScalars.count
            return length >= 8 && length <= 160
                && ["送付", "お送り", "いたします", "申し上げます", "ご案内", "差し上げ"]
                    .contains { answer.contains($0) }
        case "code_py_bsearch":
            return answer.contains("def binary_search(") && answer.contains("return")
        case "code_py_palin":
            return answer.contains("def is_palindrome(") && answer.contains("return")
        default:
            return false
        }
    }

    private static func extractFence(_ answer: String, language: String) -> String {
        let pattern = "```(?:" + language + ")?\\s*\\n(.*?)```"
        guard let regex = try? NSRegularExpression(pattern: pattern, options: [.dotMatchesLineSeparators, .caseInsensitive]),
              let match = regex.firstMatch(in: answer, range: NSRange(answer.startIndex..., in: answer)),
              let range = Range(match.range(at: 1), in: answer)
        else { return answer }
        return String(answer[range]).trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
