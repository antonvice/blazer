// Deterministic synthetic source documents. No prompt comes from a timed run.
import assert from 'node:assert/strict'
import {writeFileSync} from 'node:fs'
const tasks={}
const cases=[
 ['bikes','neighborhood bicycle library','borrowers','loaner lights','west depot','north kiosk','a wet first weekend','a missing lock key'],
 ['ceramics','evening ceramics course','students','clay kits','wheel room','glaze room','an early gallery opening','a delayed kiln cycle'],
 ['orchard','apple picking cooperative','families','returnable crates','upper orchard','farm stand','a bumper crop','an uneven cart path'],
 ['repair','community mending club','neighbors','sewing kits','market hall','library loft','a clothing swap','a late fabric delivery'],
 ['stage','amateur theatre festival','actors','costume sets','main stage','dance studio','a sold-out matinee','a misplaced garment bag'],
 ['boats','canal history tour','visitors','audio guides','lock house','stone bridge','a school reunion','a confusing map legend'],
 ['radio','oral history archive','interviewers','field recorders','listening room','reading room','a family history weekend','a noisy air conditioner'],
 ['garden','balcony gardening class','tenants','seed trays','roof garden','atrium','an unusually dry month','a duplicated sign-up form'],
 ['trails','volunteer trail survey','walkers','survey notebooks','east loop','lake trail','a birdwatching meetup','an outdated trail map'],
 ['books','pop-up bookshop','readers','display boxes','old station','arcade','a local author talk','a reversed delivery label'],
 ['chess','school chess league','players','chess clocks','club room','town hall','a visiting team','an incorrect room number'],
 ['bakery','weekly bread exchange','bakers','basket liners','court kitchen','river pavilion','a neighborhood breakfast','a late flour delivery'],
 ['prints','weekend printmaking workshop','artists','lino blocks','ink studio','press room','a poster fair','a sticking drawer'],
 ['science','mobile science museum','teachers','optics kits','planetarium','discovery lab','a school holiday','a calendar conflict'],
 ['seaside','seashore sketching retreat','sketchers','folding stools','pier shelter','beach hut','a surprise fog bank','a locked storage closet'],
 ['studio','independent podcast studio','hosts','microphones','blue booth','editing suite','a live panel','a broken booking link'],
 ['weave','community weaving program','weavers','yarn bundles','mill annex','loom room','an open house','a mixed-up color chart'],
 ['tutor','adult literacy circle','tutors','lesson folders','civic center','college lounge','a new evening class','a shortened bus schedule'],
 ['camp','outdoor photography weekend','photographers','tripods','wetland hide','ridge lookout','an early sunrise','a rescheduled shuttle'],
 ['craft','wooden toy fair','makers','table covers','courtyard','exhibit hall','a charity auction','a torn banner'],
 ['jazz','youth jazz orchestra','musicians','music stands','rehearsal hall','recital room','a guest conductor','a missing sheet of music'],
 ['ferry','island commuter survey','passengers','route cards','quay office','island terminal','a summer schedule','a cancellation notice'],
 ['maps','historical map digitization project','volunteers','map sleeves','map room','scanning desk','an estate donation','a duplicated catalog number'],
 ['puppet','traveling puppet show','performers','prop boxes','school gym','town square','a last-minute encore','a lost backdrop'],
 ['choir','neighborhood choir','singers','score folders','assembly room','music library','a joint concert','a room echo'],
 ['tea','tea tasting club','members','sample tins','tea room','patio','a harvest celebration','a mislabeled shipment'],
 ['dance','folk dance society','dancers','ribbon sets','winter hall','ballroom','a visiting instructor','a late accompanist'],
 ['stars','public astronomy night','stargazers','star charts','meadow','observatory','a lunar eclipse','a cloud forecast'],
 ['bloom','flower arranging course','florists','practice vases','greenhouse','floral studio','a wedding showcase','a new opening time'],
 ['cafe','board game cafe','customers','game manuals','quiet corner','window tables','a student social','a mixed-up reservation']
]
const names=['Mara','Leon','Kai','Ellis','Nia','Jo','Alma','Owen','Iris','Teo']
const asks=[
 'Talk me through how to handle next week as a first-time organizer. I am nervous about letting people down. Use specific moments from the notes, offer sample phrases I could say, and explain what I can leave until later. Aim for 350 words.',
 'Write the opening 500 words of a realistic short story about two people who interpret these notes differently. Begin in the middle of a conversation. Weave in two specific incidents and give the narrator a surprising but plausible motive.',
 'Turn the entries into a JSON array ordered by day. Each object needs keys day, place, expected, arrived, returned, observation and follow_up. Preserve the original numbers, quote the observation verbatim and propose a specific follow-up sentence. Return the entire array and nothing else.',
 'Write a detailed handover memo for the next shift. Compare both locations with concrete examples. Show which counts cannot be reconciled from these notes, flag guesses and distinguish two plausible explanations. Give the team a checklist for tomorrow. Use about 400 words.',
 'Build a small JavaScript program for the coordinator. Include a parser for the actual lines below, an example record, code to summarize attendance by place and at least three tests for messy input. Explain how you avoid counting expected people as arrivals. Include complete runnable source.',
 '请用中文给第一次参加活动的朋友写一封自然、亲切的长信。根据下面的工作记录具体描述三天里发生的事情，比较两个地点，解释数字能说明什么、不能说明什么。给出下一周的实际建议。至少写六百字。'
]
const types=['advice','fiction','extract','analysis','code','chinese']
for (const [i,[id,org,people,items,a,b,event,issue]] of cases.entries()){
  // Five different groups per task, with each task represented in both halves.
  const style=(i+Math.floor(i/6))%6
  const lines=[]
  for(let j=0;j<9+3*(i%3);j++){
    const p=names[(i+j)%10],place=(j+i)%2?a:b
    const expected=12+(i*7+j*13)%35,arrived=expected+(i*17+j*5)%13-8
    const returned=(i*11+j*3)%9+4
    const note=[
      p+' asked us to keep the last two places open until noon. One regular said the printed timetable was easier to use than the new website.',
      'A visitor mentioned '+issue+'. '+p+' wrote down the details but did not change the counts on the shared sheet.',
      'Three '+people+' came together from the other site. We counted each person at the door. Nobody checked whether their names had already been recorded there.',
      p+' found four extra '+items+' in a cupboard after closing. They belong to a different group and are excluded from the returns column.',
      'Everyone was talking about '+event+'. A few people wanted to stay longer, although the room was already promised to another team.',
      'The first hour was quiet. '+p+' suggested opening later on weekdays. This was also the only day the local bus arrived after the start.',
      'Two groups traded places. The sign-in sheet moved with them. '+p+' copied the totals into the book at the end of the afternoon.',
      'Someone left a postcard thanking the volunteers. There was also a request for clearer directions between the '+a+' and the '+b+'.',
      p+' noted that the waiting list was longer than expected. No one contacted people on the list until the afternoon session had started.',
      'We tested a separate table for people returning '+items+'. Several people only stopped by to make a return. They did not sign in.',
      'The organizer asked '+p+' to repeat the introduction twice. Two regulars offered to help next month if they could come in together.',
      p+' moved the welcome desk closer to the door. One person suggested adding a quiet first session for anyone unfamiliar with the group.',
      'A small parcel arrived without a label. '+p+' left it at the front desk and asked both teams to look for a missing delivery.',
      'The last session ended early. A few '+people+' stayed behind to reorganize the '+items+'. We have no separate list of who helped.',
      p+' read the feedback aloud. The clearest request was to publish schedule changes in one place and name a backup contact.'
    ][(j+3*i)%15]
    lines.push('Day '+(j+1)+' | '+place+' | expected '+expected+' | arrived '+arrived+' | returned '+returned+' | '+note)
  }
  const intro='I help run a '+org+'. Here is our private working diary for the last few sessions. We welcome '+people+' at the '+a+' and the '+b+'. Returns count individual '+items+', not people. Expected means reservations at opening. Someone may visit both sites. The notes were written by different volunteers. We are getting ready for '+event+' and trying to understand what happened with '+issue+'.'
  tasks[types[style]+'_'+id]=[{role:'user',content:[intro,lines.join('\n'),asks[style]].join('\n\n')}]
}
assert.equal(Object.keys(tasks).length,30)
for(const k of types)assert.equal(Object.keys(tasks).filter(t=>t.startsWith(k+'_')).length,5)
writeFileSync(process.argv[2],JSON.stringify(tasks,null,2)+'\n',{flag:'wx'})
