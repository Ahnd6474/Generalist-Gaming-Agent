"""Private outcome-only audit: no hidden card symbols and no automatic input."""
from dataclasses import replace
GAME='general_memory_v1'
ENTRY='06-memory-match/index.html'
SHA='35cd1883945c26252b3441bc852a484b175e63b6a400f05fe638cac13390420c'
CONTRACT='memory-input-outcome-v1'

HELPER="""
  const __ggaMemoryCredit={contract:'memory-input-outcome-v1',generation:0,serial:0,events:[]};
  function __ggaMemoryEvent(kind,elements){
    const cards=(elements||[]).map(e=>Array.prototype.indexOf.call(board.children,e));
    __ggaMemoryCredit.events.push({serial:++__ggaMemoryCredit.serial,
      generation:__ggaMemoryCredit.generation,kind,cards,moves,pairs:matchedPairs});
    if(__ggaMemoryCredit.events.length>16)__ggaMemoryCredit.events.shift();
  }
"""


def instrument(game):
    if game.spec.id!=GAME:return game
    if game.provenance['assets_sha256'].get(ENTRY)!=SHA:raise ValueError('Memory audit requires pinned original game')
    from gga.state import Hook
    replacements=[
        ('  var moves = 0;', '  var moves = 0;\n'+HELPER),
        ("    if (lockBoard || this.classList.contains('flipped') || this.classList.contains('matched')) return;",
         "    if (lockBoard || this.classList.contains('flipped') || this.classList.contains('matched')) { __ggaMemoryEvent(lockBoard?'ignored_busy':this.classList.contains('matched')?'ignored_matched':'ignored_faceup',[this]); return; }"),
        ('      firstCard = this;',"      firstCard = this;\n      __ggaMemoryEvent('first_reveal',[this]);"),
        ("    if (firstCard.dataset.icon === this.dataset.icon) {", "    var __ggaPair=[firstCard,this];\n    if (firstCard.dataset.icon === this.dataset.icon) {"),
        ('      matchedPairs++;',"      matchedPairs++;\n      __ggaMemoryEvent('match',__ggaPair);"),
        ('      var a = firstCard, b = this;',"      var a = firstCard, b = this;\n      __ggaMemoryEvent('mismatch',__ggaPair);"),
        ('  function reset() {',"  function reset() {\n    __ggaMemoryCredit.generation++; __ggaMemoryEvent('reset',[]);"),
        ('details:({pairs:matchedPairs,moves,won:matchedPairs===8})',
         'details:({pairs:matchedPairs,moves,won:matchedPairs===8,memory_audit:{...__ggaMemoryCredit,events:__ggaMemoryCredit.events.map(e=>({...e,cards:e.cards.slice()}))}})'),
    ]
    hook=Hook(ENTRY,SHA,replace=tuple(replacements))
    return replace(game,reader=replace(game.reader,hooks=(*game.reader.hooks,hook)))
