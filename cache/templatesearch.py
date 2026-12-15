import urllib.request, urllib.parse, json
for kind,q in [('repositories','icme2027'),('commits','"ieeeconf.cls" committer-date:>2026-10-20'),('commits','"ICME 2027" "template"'),('commits','"ieeeconf" "SPS"'),('repositories','"IEEE Signal Processing Society" conference template')]:
 try:
  a=json.load(urllib.request.urlopen("https://api.github.com/search/"+kind+"?q="+urllib.parse.quote(q)+"&per_page=40",timeout=12))
  print(q,a['total_count'])
  for i in a['items'][:28]:
   if kind=='commits':print(i["repository"]["full_name"],i['sha'][:9],i["commit"]["message"][:76].replace('\n',' '))
   else:print(i['full_name'],(i["description"] or '')[:40])
 except Exception as e: print(e)
