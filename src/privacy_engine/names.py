"""Common given names for the uncued-name heuristic.

Written for this project from general knowledge; not copied from a dataset.
Words that are also ordinary English words, months or places (May, Will, Grace,
Jordan, Sydney ...) are left out on purpose, so the list errs towards missing a
name rather than masking ordinary text. A name not listed here is only found
by the other rules or a model.
"""

GIVEN = frozenset("""
aaron abdul abdullah abigail adam adeline adrian agnes ahmad ahmed aiden aisha akash alan albert alberto
alejandro aleksandr alex alexander alexandra alexei alfred ali alice alicia alison amanda amir amira amit
amy ana anand anders andrea andreas andrei andrew andy angela angelo anil anita anjali ann anna anne
annette anthony antoine antonio anya arjun arthur arun ashley asif aurora ayesha barbara beatrice ben
benjamin bernard beth betty bianca boris brandon brenda brian bruce bruno camila carl carla carlos
carmen carol caroline carolyn catherine cecilia chandra charles charlotte chen cheng chloe chris christian
christina christine christopher claire clara claudia colin connor craig cynthia dalia daniel daniela
danielle darius david deborah deepak denise dennis derek diana diego dimitri dmitri dominic donald
donna dorothy douglas duncan edith eduardo edward elena eleanor elif elizabeth ella ellen emil emily
emma enrique eric erik esther ethan eugene eva evelyn fabian fatima felipe felix fernando fiona
francesca francis francisco frank franz frederick gabriel gabriela gareth gary gaurav george gerald
gerard gina giovanni giulia gloria gordon gregory gustavo hamid hana hannah hans harish harold harry
hassan heather hector heidi helen helena henrik henry hiroshi hugo hussein ian ibrahim igor ines ingrid
irene isaac isabel isabella ivan jack jacob jacqueline james jamie jane janet janice jason javier
jean jeffrey jennifer jeremy jessica joan joanna joao joel johan johann john jonathan jorge jose
josef joseph joshua juan judith julia julian juliana julie justin kai karen karim karin karl kate
katherine kathleen kavya keith kelly kenji kenneth kevin khalid kim kumar kyle lakshmi larissa laura
lauren lawrence leila lena leonardo leonid lily linda lisa liam lorenzo louis lucas lucia luis luka
lukas maaya magdalena mahmoud malik manuel marcel marco marcus margaret maria mariam marie marina
mario marisa martha martin martina mary maryam mateo matteo matthew maureen maya mehmet melissa
michael michelle miguel mikhail miriam mohamed mohammad mohammed monica muhammad nadia naomi
natalia natasha nathan neha nicholas nicola nicolas nikhil nikolai nina noah nora nur olga oliver
olivia omar oscar pablo pamela patricia patrick paul paula pedro peter philip pierre pooja priya
rachel rafael rahul raj rajesh ralph ramesh raquel rashid raymond rebecca ricardo richard rita
robert roberto rohan roman ronald rosa ruth ryan sabrina samantha samir samuel sandra sanjay sara
sarah sean sebastian sergei sergio shanti sharon sheila shirley siddharth simon sofia sonia sophia
sophie stefan stefano stephanie stephen steven susan suresh svetlana sven tamara tanya teresa thomas
timothy tomas tomasz valentina vanessa vera veronica victor vikram vincent vivek walter wei wendy
william xavier yasmin yusuf yuki yuri zainab zara zhang
""".split())
