import urllib.request as u,html,re,concurrent.futures
links=dict(
yan='https://openaccess.thecvf.com/content/CVPR2021/html/Yan_Positive-Congruent_Training_Towards_Regression-Free_Model_Updates_CVPR_2021_paper.html',
closer='https://openaccess.thecvf.com/content/CVPR2024/html/Silva-Rodriguez_A_Closer_Look_at_the_Few-Shot_Adaptation_of_Large_Vision-Language_CVPR_2024_paper.html',
kravets='https://openaccess.thecvf.com/content/ICCV2025/html/Kravets_Rethinking_Few_Shot_CLIP_Benchmarks_A_Critical_Analysis_in_the_ICCV_2025_paper.html',
launch='https://proceedings.neurips.cc/paper_files/paper/2016/hash/dc5c768b5dc76a084531934b34601977-Abstract.html',
prob='https://proceedings.neurips.cc/paper_files/paper/2021/hash/012d9fe15b2493f21902cd55603382ec-Abstract.html',
proto='https://proceedings.neurips.cc/paper_files/paper/2017/hash/cb8da6767461f2812ae4290eac7cbc42-Abstract.html',
coop='https://arxiv.org/abs/2109.01134',
ridge='https://arxiv.org/abs/1805.08136',
tip='https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/136950487.php')
def get(item):
 key,url=item
 try:
  s=u.urlopen(url,timeout=20).read().decode()
  open(key+'.html','w').write(s)
  lines=re.findall(r'(?:citation_author|citation_title|citation_firstpage|citation_lastpage)" content="([^"]+)',s)
  print(key,html.unescape(' | '.join(lines))[:480],re.findall(r'@(?:InProceedings|inproceedings)\{.*?\n\}',s,re.S)[:1])
 except Exception as err: print(key,err)
with concurrent.futures.ThreadPoolExecutor(6) as ex: list(ex.map(get,links.items()))
