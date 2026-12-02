grammar Hardware;

file: 'import' 'isa' isa=ID 'from' path=PATH
      'hardware' name=ID ('implements' | 'models') target=ID '{' (memory | mapping | unitDecl | cost | timing)* '}' EOF;
memory: 'memory' name=ID '{' property* '}';
property: name=ID '=' (amount=UINT unit=ID ('/' denominator=ID)? | choice=ID);
unitDecl: 'unit' name=ID '{' 'throughput' '=' amount=UINT work=ID '/' period=ID '}';
mapping: 'map' '$' bank=ID 'to' target=ID;
cost: 'cost' instruction=ID (params='(' (args+=ID (',' args+=ID)*)? ')')?
      '=' amount=UINT unit=ID;
timing: 'timing' model=ID '{' property* '}';

ID: [a-zA-Z_] [a-zA-Z_0-9]*;
UINT: [0-9]+;
PATH: '"' ~["\r\n]+ '"';
WS: [ \t\r\n]+ -> skip;
COMMENT: '//' ~[\r\n]* -> skip;
