// 標準入力の各行を読み（ローマ字）に直す。漢字とかなの表記の違いを発音の誤りと数えないため。
import Foundation

while let line = readLine() {
  let text = line as CFString
  let range = CFRangeMake(0, CFStringGetLength(text))
  let tokenizer = CFStringTokenizerCreate(nil, text, range, kCFStringTokenizerUnitWord, Locale(identifier: "ja_JP") as CFLocale)
  var out = ""
  while !CFStringTokenizerAdvanceToNextToken(tokenizer).isEmpty {
    if let latin = CFStringTokenizerCopyCurrentTokenAttribute(tokenizer, kCFStringTokenizerAttributeLatinTranscription) as? String {
      out += latin
    }
  }
  print(out)
}
